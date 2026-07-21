from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional
import json
import math
import random
import re
import time

from .accelerator import get_accelerator_info
from .config import K3QNativeConfig
from .training import _extract_sft_from_object, extract_texts_from_file, is_validation_path, iter_training_files


DEFAULT_LARGE_RUN_SOURCES = [
    "examples/curated/german_core_v2_train.jsonl",
    "examples/curated/german_core_v2_val.jsonl",
    "examples/curated/german_curriculum_v1_train.jsonl",
    "examples/curated/german_curriculum_v1_val.jsonl",
    "examples/curated/core_de_chat_2k_train.jsonl",
    "examples/curated/core_de_chat_2k_val.jsonl",
    "examples/curated/clean_de_chat_2k_train.jsonl",
    "examples/curated/clean_de_chat_2k_val.jsonl",
    "examples/curated/hard_prompt_contrast_train.jsonl",
    "examples/curated/hard_prompt_contrast_val.jsonl",
    "examples/crystal_release/crystal_release_contrast_train.jsonl",
    "examples/crystal_release/crystal_release_contrast_val.jsonl",
    "examples/de_robust_chat_sft_extensive.jsonl",
    "examples/de_seed_training_extensive.jsonl",
    "examples/de_seed_training_extensive_qa.txt",
    "examples/bootstrap_training.txt",
    "examples/hf_mayflower/alpaca-gpt4_de/alpaca_gpt4_de_sft.jsonl",
    "examples/hf_mayflower/alpaca-gpt4_de/alpaca_gpt4_de_val.jsonl",
    "examples/hf_mayflower/oasst_de/oasst_de_sft.jsonl",
    "examples/hf_mayflower/oasst_de/oasst_de_val.jsonl",
]

OUTPUT_DIR = "outputs/large_knowledge_chat_run"
PACK_DIR = "examples/large_run"
TRAIN_PACK = "large_knowledge_chat_train.jsonl"
VAL_PACK = "large_knowledge_chat_val.jsonl"

DEFAULT_SMALL_TEST_KNOWLEDGE_RATIO = 0.35
DEFAULT_LARGE_RUN_KNOWLEDGE_RATIO = 0.45


@dataclass(frozen=True)
class LargeRunRecord:
    text: str
    source: str
    split: str
    group: str
    chars: int


@dataclass
class SourceAudit:
    path: str
    split: str
    samples: int
    knowledge: int
    chat: int
    avg_chars: float
    max_chars: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LargeRunPlan:
    profile: str
    accelerator: str
    device: str
    train_samples: int
    validation_samples: int
    epochs: int
    batch_size: int
    sft_steps: int
    repair_steps: int
    learning_rate: float
    repair_learning_rate: float
    note: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _rel(root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except Exception:
        return str(path)


def discover_default_sources(root: Path) -> List[Path]:
    out: List[Path] = []
    for rel in DEFAULT_LARGE_RUN_SOURCES:
        path = root / rel
        if path.exists() and path.is_file():
            out.append(path)
    return out


def _norm_key(text: str) -> str:
    compact = re.sub(r"\s+", " ", (text or "").strip().casefold())
    return compact[:512]


def _has_chat_roles(text: str) -> bool:
    roles = [m.group(1).strip().casefold() for m in re.finditer(r"(?im)^[ \t]*(user|benutzer|assistant|model|bot)\s*:\s*", text or "")]
    return any(r in {"user", "benutzer"} for r in roles) and any(r in {"assistant", "model", "bot"} for r in roles)


def classify_sample(text: str, metadata: Optional[dict[str, Any]] = None) -> str:
    """Classify samples without topic words.

    Explicit dataset metadata wins. Otherwise the split is based on structure:
    role-formatted user/assistant examples are chat; plain/document examples
    are knowledge.
    """
    meta_group = str((metadata or {}).get("group") or (metadata or {}).get("type") or "").strip().casefold()
    if meta_group in {"chat", "dialog", "sft"}:
        return "chat"
    if meta_group in {"knowledge", "fact", "document", "pretrain"}:
        return "knowledge"
    return "chat" if _has_chat_roles(text) else "knowledge"


def _extract_texts_with_metadata(path: Path) -> List[tuple[str, dict[str, Any]]]:
    if path.suffix.lower() not in {".jsonl", ".json"}:
        return [(text, {}) for text in extract_texts_from_file(path)]
    items: List[tuple[str, dict[str, Any]]] = []
    parsed_lines = 0
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            parsed_lines += 1
            if isinstance(obj, dict):
                metadata = {key: obj.get(key) for key in ["group", "type", "source", "source_file", "split"] if key in obj}
                extracted = _extract_sft_from_object(obj)
                items.extend((text, metadata) for text in extracted)
            elif isinstance(obj, str):
                items.append((obj, {}))
    if parsed_lines:
        return items
    return [(text, {}) for text in extract_texts_from_file(path)]


def recommend_knowledge_ratio(train_limit: int, profile: str = "balanced") -> float:
    profile = (profile or "balanced").strip().lower()
    if int(train_limit or 0) <= 40000 and profile != "deep":
        return DEFAULT_SMALL_TEST_KNOWLEDGE_RATIO
    return DEFAULT_LARGE_RUN_KNOWLEDGE_RATIO


def _iter_source_records(root: Path, source: Path) -> tuple[SourceAudit, List[LargeRunRecord]]:
    items = _extract_texts_with_metadata(source)
    split = "validation" if is_validation_path(source) else "train"
    rel = _rel(root, source)
    records: List[LargeRunRecord] = []
    chars = [len(t) for t, _ in items]
    for text, metadata in items:
        clean = (text or "").strip()
        if len(clean) < 8:
            continue
        group = classify_sample(clean, metadata)
        records.append(LargeRunRecord(clean, rel, split, group, len(clean)))
    audit = SourceAudit(
        path=rel,
        split=split,
        samples=len(records),
        knowledge=sum(1 for r in records if r.group == "knowledge"),
        chat=sum(1 for r in records if r.group != "knowledge"),
        avg_chars=(sum(chars) / max(1, len(chars))) if chars else 0.0,
        max_chars=max(chars) if chars else 0,
    )
    return audit, records


def collect_large_run_records(root: Path, sources: Iterable[Path]) -> tuple[List[SourceAudit], List[LargeRunRecord]]:
    audits: List[SourceAudit] = []
    records: List[LargeRunRecord] = []
    seen: set[str] = set()
    for source in sources:
        if not source.exists() or not source.is_file():
            continue
        audit, source_records = _iter_source_records(root, source)
        audits.append(audit)
        for record in source_records:
            key = _norm_key(record.text)
            if key and key not in seen:
                seen.add(key)
                records.append(record)
    return audits, records


def _take_balanced(records: List[LargeRunRecord], limit: int, knowledge_ratio: float, seed: int) -> List[LargeRunRecord]:
    if limit <= 0 or len(records) <= limit:
        return list(records)
    rnd = random.Random(seed)
    knowledge = [r for r in records if r.group == "knowledge"]
    chat = [r for r in records if r.group != "knowledge"]
    rnd.shuffle(knowledge)
    rnd.shuffle(chat)
    target_knowledge = max(0, min(limit, int(round(limit * knowledge_ratio))))
    picked = knowledge[:target_knowledge] + chat[: max(0, limit - target_knowledge)]
    if len(picked) < limit:
        used = {_norm_key(r.text) for r in picked}
        remainder = [r for r in knowledge[target_knowledge:] + chat[max(0, limit - target_knowledge) :] if _norm_key(r.text) not in used]
        rnd.shuffle(remainder)
        picked.extend(remainder[: limit - len(picked)])
    rnd.shuffle(picked)
    return picked[:limit]


def _write_pack(records: List[LargeRunRecord], path: Path, split: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for i, record in enumerate(records, 1):
            handle.write(
                json.dumps(
                    {
                        "text": record.text,
                        "source_file": record.source,
                        "group": record.group,
                        "split": split,
                        "large_run_index": i,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _summary(records: List[LargeRunRecord]) -> dict[str, Any]:
    return {
        "samples": len(records),
        "knowledge": sum(1 for r in records if r.group == "knowledge"),
        "chat": sum(1 for r in records if r.group != "knowledge"),
        "avg_chars": (sum(r.chars for r in records) / max(1, len(records))) if records else 0.0,
        "max_chars": max((r.chars for r in records), default=0),
    }


def recommend_large_run_plan(
    cfg: K3QNativeConfig,
    train_samples: int,
    validation_samples: int,
    profile: str = "balanced",
) -> LargeRunPlan:
    accelerator = get_accelerator_info(cfg.prefer_cuda)
    profile = (profile or "balanced").strip().lower()
    profile_factor = {"conservative": 0.75, "balanced": 1.0, "deep": 1.6}.get(profile, 1.0)
    if accelerator.available:
        batch = 8 if not accelerator.vram_gib or accelerator.vram_gib <= 8.5 else 12
        epochs = 2 if profile != "deep" else 3
        base_steps = math.ceil(max(1, train_samples) / batch * 0.85 * profile_factor)
        sft_steps = max(2500, min(14000, base_steps))
        lr = {"conservative": 1.0e-5, "balanced": 1.5e-5, "deep": 2.0e-5}.get(profile, 1.5e-5)
        note = "GPU/ROCm/CUDA-Profil: niedrige LR, chatgeschuetzter SFT-Lauf plus kurzer Repair-Abschnitt."
    else:
        batch = 8
        epochs = 1 if profile != "deep" else 2
        base_steps = math.ceil(max(1, train_samples) / batch * 0.35 * profile_factor)
        sft_steps = max(1200, min(3500, base_steps))
        lr = {"conservative": 1.0e-5, "balanced": 1.2e-5, "deep": 1.5e-5}.get(profile, 1.2e-5)
        note = "CPU-Profil: niedrige LR und gedeckelte Schritte, damit der Lauf kontrollierbar bleibt."
    repair_steps = max(120, min(900, int(round(sft_steps * 0.10))))
    return LargeRunPlan(
        profile=profile,
        accelerator=accelerator.label,
        device=accelerator.device,
        train_samples=int(train_samples),
        validation_samples=int(validation_samples),
        epochs=epochs,
        batch_size=batch,
        sft_steps=sft_steps,
        repair_steps=repair_steps,
        learning_rate=lr,
        repair_learning_rate=max(lr * 0.5, 5.0e-6),
        note=note,
    )


def build_large_run_pack(
    cfg: K3QNativeConfig,
    sources: Optional[Iterable[Path]] = None,
    *,
    train_limit: int = 30000,
    validation_limit: int = 3000,
    knowledge_ratio: Optional[float] = None,
    seed: int = 78,
    profile: str = "balanced",
) -> dict[str, Any]:
    root = Path(cfg.root_dir).resolve()
    ratio = recommend_knowledge_ratio(train_limit, profile=profile) if knowledge_ratio is None else float(knowledge_ratio)
    selected_sources = iter_training_files(sources or discover_default_sources(root))
    audits, records = collect_large_run_records(root, selected_sources)
    train_pool = [r for r in records if r.split == "train"]
    validation_pool = [r for r in records if r.split == "validation"]
    train = _take_balanced(train_pool, int(train_limit), ratio, seed)
    validation = _take_balanced(validation_pool, int(validation_limit), ratio, seed + 1)
    plan = recommend_large_run_plan(cfg, len(train), len(validation), profile=profile)

    pack_dir = root / PACK_DIR
    train_path = pack_dir / TRAIN_PACK
    validation_path = pack_dir / VAL_PACK
    _write_pack(train, train_path, "train")
    _write_pack(validation, validation_path, "validation")

    warnings: List[str] = []
    if not validation:
        warnings.append("Keine Validation-Samples im Large-Run-Pack.")
    if len(train) < min(1000, train_limit):
        warnings.append("Trainingsmenge ist kleiner als erwartet.")
    if len(validation) < min(200, validation_limit):
        warnings.append("Validation-Menge ist kleiner als erwartet.")
    if _summary(train)["chat"] <= 0:
        warnings.append("Keine Chat-Samples im Trainingssplit erkannt.")
    if _summary(train)["knowledge"] <= 0:
        warnings.append("Keine Knowledge-Samples im Trainingssplit erkannt.")

    report = {
        "created_at": _now(),
        "train_path": str(train_path),
        "validation_path": str(validation_path),
        "sources": [str(p) for p in selected_sources],
        "source_audit": [a.as_dict() for a in audits],
        "pool": {
            "train": _summary(train_pool),
            "validation": _summary(validation_pool),
            "deduped_total": len(records),
        },
        "selected": {
            "train": _summary(train),
            "validation": _summary(validation),
            "knowledge_ratio_target": ratio,
        },
        "plan": plan.as_dict(),
        "warnings": warnings,
    }
    out_dir = root / OUTPUT_DIR
    write_large_run_report(report, out_dir)
    return report


def write_large_run_report(report: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "latest.json"
    md_path = out_dir / "latest.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    selected = report.get("selected") or {}
    train = selected.get("train") or {}
    validation = selected.get("validation") or {}
    plan = report.get("plan") or {}
    lines = [
        "# Large Knowledge + Chat Run",
        "",
        f"Erstellt: `{report.get('created_at')}`",
        "",
        "## Pack",
        f"- Train: `{report.get('train_path')}`",
        f"- Validation: `{report.get('validation_path')}`",
        f"- Train-Samples: `{train.get('samples', 0)}` knowledge=`{train.get('knowledge', 0)}` chat=`{train.get('chat', 0)}`",
        f"- Validation-Samples: `{validation.get('samples', 0)}` knowledge=`{validation.get('knowledge', 0)}` chat=`{validation.get('chat', 0)}`",
        "",
        "## Empfohlener Lauf",
        f"- Profil: `{plan.get('profile')}`",
        f"- Accelerator: `{plan.get('accelerator')}` auf `{plan.get('device')}`",
        f"- SFT: `--steps {plan.get('sft_steps')} --epochs {plan.get('epochs')} --batch {plan.get('batch_size')} --lr {plan.get('learning_rate')}`",
        f"- Repair: `--repair-steps {plan.get('repair_steps')} --repair-lr {plan.get('repair_learning_rate')}`",
        f"- Hinweis: {plan.get('note')}",
    ]
    warnings = report.get("warnings") or []
    lines.extend(["", "## Warnungen"])
    if warnings:
        lines.extend(f"- {w}" for w in warnings)
    else:
        lines.append("- keine")
    lines.extend(["", "## Quellen"])
    for audit in report.get("source_audit", []):
        lines.append(
            f"- `{audit.get('path')}` split=`{audit.get('split')}` samples=`{audit.get('samples')}` "
            f"knowledge=`{audit.get('knowledge')}` chat=`{audit.get('chat')}`"
        )
    lines.extend(["", "## Naechster Befehl"])
    lines.append(
        "`python scripts/run_large_knowledge_chat_stage.py --execute "
        f"--knowledge-ratio {selected.get('knowledge_ratio_target', DEFAULT_SMALL_TEST_KNOWLEDGE_RATIO)} "
        f"--steps {plan.get('sft_steps')} --repair-steps {plan.get('repair_steps')} "
        f"--epochs {plan.get('epochs')} --batch {plan.get('batch_size')} "
        f"--lr {plan.get('learning_rate')} --repair-lr {plan.get('repair_learning_rate')}`"
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}

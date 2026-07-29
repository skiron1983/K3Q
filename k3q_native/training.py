
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional, Dict, Any
import csv
import json
import time
import math
import os
import random
import shutil
import re

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import Dataset, DataLoader, Subset

from .accelerator import get_accelerator_info
from .atomic_io import atomic_write_text
from .config import K3QNativeConfig
from .crystal import build_crystal_from_texts
from .memory import CrystalMemoryStore
from .genome import export_genome_pack
from .model import FractalCrystalLM, load_checkpoint, load_optimizer_state, save_checkpoint
from .tokenizer import ByteTokenizer
from .policy import SafetyPolicy
from .log import logger

SUPPORTED_SUFFIXES = {
    ".txt", ".md", ".jsonl", ".json", ".csv", ".py", ".js", ".ts", ".html", ".css", ".rs", ".go", ".java", ".cpp", ".c", ".h", ".yaml", ".yml"
}

VALIDATION_NAME_MARKERS = {"val", "valid", "validation", "validierung", "dev", "eval", "test"}


@dataclass
class PrepResult:
    message: str
    chunks: int
    corpus_path: Path
    memory_meta_path: Path
    genome_pack_path: Optional[Path] = None


@dataclass
class TrainResult:
    message: str
    checkpoint_path: Path
    trained_steps: int
    loss: float = 0.0
    eval_score: float = 0.0


def read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1", errors="replace")






def _clean_field(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).replace("\r\n", "\n").strip()


def _strip_leaky_prefixes(text: str) -> str:
    """Remove common leaked chat/metadata prefixes from model answers.

    This is used only while preparing training data; it prevents fields such as
    assistant:, response:, language:, source: from becoming the content target.
    """
    text = _clean_field(text)
    for prefix in ["assistant:", "Antwort:", "response:", "completion:"]:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    return text


def _format_chat_sample(prompt: str, completion: str) -> str:
    prompt = _strip_leaky_prefixes(prompt)
    completion = _strip_leaky_prefixes(completion)
    if not prompt or not completion:
        return ""
    # Keep one consistent training template. The model is primed at inference with
    # `user: ...\nassistant: `, so this template teaches the desired continuation
    # without dumping raw JSON metadata into the answer.
    return f"user: {prompt}\nassistant: {completion}"


_ROLE_LINE_RE = re.compile(r"(?im)^[ \t]*(user|benutzer|assistant|model|bot|system|developer)\s*:\s*")
_ASSISTANT_ROLES = {"assistant", "model", "bot"}


def _byte_pos(text: str, char_pos: int) -> int:
    return len(text[:char_pos].encode("utf-8", errors="replace"))


def _assistant_target_mask_uncached(text: str) -> bytes:
    """Return per-target-byte SFT mask as compact bytes.

    Target index 0 corresponds to the first text byte, and the last index
    corresponds to EOS. Only assistant content is optimized when chat roles are
    present; prompts and role labels remain conditioning context.
    """
    encoded_len = len(text.encode("utf-8", errors="replace"))
    mask = bytearray(encoded_len + 1)
    markers = list(_ROLE_LINE_RE.finditer(text))
    if not markers:
        return bytes([1]) * (encoded_len + 1)

    has_assistant_span = False
    for i, marker in enumerate(markers):
        role = marker.group(1).strip().lower()
        if role not in _ASSISTANT_ROLES:
            continue
        start_char = marker.end()
        end_char = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        if not text[start_char:end_char].strip():
            continue
        start = _byte_pos(text, start_char)
        end = _byte_pos(text, end_char)
        for j in range(start, min(end, encoded_len)):
            mask[j] = 1
        if end >= encoded_len:
            mask[encoded_len] = 1
        has_assistant_span = True
    return bytes(mask) if has_assistant_span else bytes([1]) * (encoded_len + 1)


@lru_cache(maxsize=1024)
def compute_mask(text: str) -> bytes:
    """Compute and cache assistant target masks for repeated SFT samples.

    Args:
        text: Wrapped training sample.

    Returns:
        A byte mask with 1 for optimized assistant bytes and 0 otherwise.
    """
    return _assistant_target_mask_uncached(text)


def _assistant_target_mask(text: str) -> List[bool]:
    if len(text) > 10_000:
        mask = _assistant_target_mask_uncached(text)
    else:
        mask = compute_mask(text)
    return [bool(value) for value in mask]


def _assistant_target_weights(text: str, prefix_bytes: int = 96, prefix_weight: float = 3.0) -> List[float]:
    encoded_len = len(text.encode("utf-8", errors="replace"))
    weights = [1.0] * (encoded_len + 1)
    markers = list(_ROLE_LINE_RE.finditer(text))
    if not markers:
        return weights
    prefix_bytes = max(0, int(prefix_bytes or 0))
    prefix_weight = max(1.0, float(prefix_weight or 1.0))
    if prefix_bytes <= 0 or prefix_weight <= 1.0:
        return weights
    for i, marker in enumerate(markers):
        role = marker.group(1).strip().lower()
        if role not in _ASSISTANT_ROLES:
            continue
        start_char = marker.end()
        end_char = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        if not text[start_char:end_char].strip():
            continue
        start = _byte_pos(text, start_char)
        end = _byte_pos(text, end_char)
        for j in range(start, min(end, start + prefix_bytes, encoded_len)):
            weights[j] = prefix_weight
    return weights


def _crystal_conditioning_text(text: str) -> str:
    """Return inference-like conditioning text for SFT crystal construction.

    During SFT the byte prefix contains the user prompt and the targets contain
    the assistant answer. The CrystalTensor must mirror inference and therefore
    must not see assistant target text while training.
    """
    markers = list(_ROLE_LINE_RE.finditer(text))
    if not markers:
        return text
    parts: List[str] = []
    for i, marker in enumerate(markers):
        role = marker.group(1).strip().lower()
        if role in _ASSISTANT_ROLES:
            continue
        start_char = marker.end()
        end_char = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        span = text[start_char:end_char].strip()
        if span:
            parts.append(f"{role}: {span}")
    return "\n".join(parts).strip() or text


def _crop_training_window(ids: List[int], target_mask: List[bool], target_weights: List[float], max_len: int) -> tuple[List[int], List[bool], List[float]]:
    """Crop long samples around the prompt-to-answer boundary.

    Keeping the final answer bytes, as older versions did, discarded the user
    prompt and the beginning of long answers. That teaches sentence tails rather
    than how to start a useful response.
    """
    if len(ids) <= max_len + 1:
        return ids, target_mask, target_weights
    true_positions = [i for i, keep in enumerate(target_mask) if keep]
    if not true_positions:
        return ids[: max_len + 1], target_mask[:max_len], target_weights[:max_len]
    first_target = true_positions[0]
    # Reserve roughly 60% for the beginning of the answer and use the rest for
    # the most recent prompt context. Short prompts still keep their BOS token.
    answer_budget = min(max_len, max(32, int(max_len * 0.60)))
    prompt_budget = max(0, max_len - answer_budget)
    start = max(0, first_target - prompt_budget)
    window = ids[start : start + max_len + 1]
    labels = target_mask[start : start + max(0, len(window) - 1)]
    weights = target_weights[start : start + max(0, len(window) - 1)]
    return window, labels, weights


def _normalize_train_mode(mode: str) -> str:
    m = (mode or "sft").strip().lower()
    aliases = {
        "auto": "sft",
        "chat": "sft",
        "assistant": "sft",
        "supervised": "sft",
        "supervised_finetune": "sft",
        "supervised-finetune": "sft",
    }
    m = aliases.get(m, m)
    return m if m in {"sft", "pretrain", "antiphase", "repair"} else "sft"


def _instruction_input_prompt(obj: Dict[str, Any]) -> str:
    instruction = _clean_field(obj.get("instruction", ""))
    inp = _clean_field(obj.get("input", ""))
    if instruction and inp:
        return instruction + "\n\n" + inp
    return instruction or inp


def _extract_sft_from_object(obj: Dict[str, Any]) -> List[str]:
    """Return clean chat samples from common SFT/JSONL schemas.

    Supported schemas include:
    - {"instruction", "input", "response"}
    - {"prompt", "completion"}
    - {"prompt", "chosen", "rejected"}  -> chosen only
    - {"messages": [{"role": ..., "content": ...}, ...]}
    - {"text": ...}

    The function deliberately ignores metadata fields such as category, skill,
    difficulty, language, source, tags, task, id, etc. to avoid metadata leakage.
    """
    out: List[str] = []
    if not isinstance(obj, dict):
        return out
    # German/general SFT: instruction + input -> response
    if "response" in obj and ("instruction" in obj or "input" in obj):
        sample = _format_chat_sample(_instruction_input_prompt(obj), obj.get("response", ""))
        if sample:
            out.append(sample)
        return out
    # Alpaca-style variant: instruction/input/output
    if "output" in obj and ("instruction" in obj or "input" in obj):
        sample = _format_chat_sample(_instruction_input_prompt(obj), obj.get("output", ""))
        if sample:
            out.append(sample)
        return out
    # Preference data: use chosen response for SFT; never train rejected as answer.
    if "prompt" in obj and "chosen" in obj:
        sample = _format_chat_sample(obj.get("prompt", ""), obj.get("chosen", ""))
        if sample:
            out.append(sample)
        return out
    if "prompt" in obj and "completion" in obj:
        sample = _format_chat_sample(obj.get("prompt", ""), obj.get("completion", ""))
        if sample:
            out.append(sample)
        return out
    if "question" in obj and "answer" in obj:
        sample = _format_chat_sample(obj.get("question", ""), obj.get("answer", ""))
        if sample:
            out.append(sample)
        return out
    if "messages" in obj and isinstance(obj["messages"], list):
        conv = []
        user_seen = False
        assistant_seen = False
        for m in obj["messages"]:
            if isinstance(m, dict):
                role = str(m.get("role", "user")).strip().lower()
                content = _clean_field(m.get("content", ""))
                if not content:
                    continue
                if role in {"assistant", "model", "bot"}:
                    if user_seen:
                        conv.append(f"assistant: {_strip_leaky_prefixes(content)}")
                        assistant_seen = True
                elif role in {"system", "developer"}:
                    # Do not train hidden system/developer metadata as visible answer.
                    continue
                else:
                    conv.append(f"user: {content}")
                    user_seen = True
        if user_seen and assistant_seen:
            out.append("\n".join(conv))
        return out
    if "conversations" in obj and isinstance(obj["conversations"], list):
        conv = []
        user_seen = False
        assistant_seen = False
        for m in obj["conversations"]:
            if isinstance(m, dict):
                role = str(m.get("from") or m.get("role") or "user").strip().lower()
                content = _clean_field(m.get("value") or m.get("content") or "")
                if not content:
                    continue
                if role in {"assistant", "model", "bot", "gpt"}:
                    if user_seen:
                        conv.append(f"assistant: {_strip_leaky_prefixes(content)}")
                        assistant_seen = True
                elif role in {"system", "developer"}:
                    continue
                else:
                    conv.append(f"user: {content}")
                    user_seen = True
        if user_seen and assistant_seen:
            out.append("\n".join(conv))
        return out
    if "text" in obj:
        text = _clean_field(obj["text"])
        if text:
            out.append(text)
        return out
    return out


def _path_name_tokens(path: Path) -> List[str]:
    return [tok for tok in re.split(r"[^a-z0-9]+", Path(path).stem.lower()) if tok]


def is_validation_path(path: Path) -> bool:
    """Classify validation/eval files by filename markers."""
    return any(tok in VALIDATION_NAME_MARKERS for tok in _path_name_tokens(Path(path)))


def iter_training_files(paths: Iterable[Path]) -> List[Path]:
    files: List[Path] = []
    for raw_path in paths or []:
        path = Path(raw_path)
        if path.is_dir():
            files.extend(
                sub
                for sub in sorted(path.rglob("*"))
                if sub.is_file() and sub.suffix.lower() in SUPPORTED_SUFFIXES
            )
        else:
            files.append(path)
    return files


def split_train_validation_paths(paths: Iterable[Path]) -> tuple[List[Path], List[Path]]:
    train_paths: List[Path] = []
    validation_paths: List[Path] = []
    for path in iter_training_files(paths):
        if is_validation_path(path):
            validation_paths.append(path)
        else:
            train_paths.append(path)
    return train_paths, validation_paths


def inspect_training_files(paths: Iterable[Path], cfg: Optional[K3QNativeConfig] = None, max_preview: int = 8) -> str:
    """Return a human-readable preview showing how files will be parsed."""
    lines = ["# Trainingsdaten-Vorschau", ""]
    total = 0
    train_total = 0
    validation_total = 0
    for path in iter_training_files(paths):
        texts = extract_texts_from_file(path)
        total += len(texts)
        if is_validation_path(path):
            validation_total += len(texts)
            usage = "Validation (Mini-Eval, nicht Training/Replay/Memory)"
        else:
            train_total += len(texts)
            usage = "Training"
        lines.append(f"## {path.name}")
        lines.append(f"Verwendung: **{usage}**")
        lines.append(f"Erkannte Samples: **{len(texts)}**")
        for i, t in enumerate(texts[:max_preview], 1):
            preview = t.replace("\n", "\\n")
            if len(preview) > 450:
                preview = preview[:450] + " ..."
            leak_terms = [term for term in ["category", "language", "source", "task", "tags", "difficulty", "rejected"] if term in preview]
            warn = f" ⚠️ mögliche Metadaten: {', '.join(leak_terms)}" if leak_terms else ""
            lines.append(f"{i}. `{preview}`{warn}")
        lines.append("")
    lines.append(f"**Gesamt erkannte Samples:** {total}")
    lines.append(f"**Training-Samples:** {train_total}")
    lines.append(f"**Validation-Samples:** {validation_total}")
    lines.append("")
    lines.append("Erwartet für Chat-SFT ist: `user: ...\\nassistant: ...`. Roh-JSON-Metadaten sollten hier nicht mehr auftauchen.")
    return "\n".join(lines)


def reset_learned_state(cfg: K3QNativeConfig, include_replay: bool = True, include_autoeval: bool = False) -> Dict[str, Any]:
    """Delete learned local state while keeping code, config and example datasets."""
    targets = [
        cfg.active_checkpoint,
        cfg.train_corpus_path,
        getattr(cfg, "validation_corpus_path", "data/validation_corpus.txt"),
        cfg.genome_pack_path,
        cfg.memory_meta_path,
        cfg.memory_vectors_path,
        cfg.crystal_memory_path,
        getattr(cfg, "replay_last_new_samples_path", "data/replay/_last_new_samples.jsonl"),
        getattr(cfg, "reflex_store_path", "data/k3q_reflexes.jsonl"),
        getattr(cfg, "proof_cache_path", "data/k3q_proof_cache.jsonl"),
        "outputs/training_status.json",
        "outputs/logs/training_log.jsonl",
        getattr(cfg, "training_quarantine_path", "data/quarantine/training_quarantine.jsonl"),
    ]
    removed: List[str] = []
    skipped: List[str] = []
    root = Path(cfg.root_dir).resolve()
    for t in targets:
        try:
            p = cfg.resolve(t).resolve()
            if not p.is_relative_to(root):
                skipped.append(str(p))
                continue
            if p.exists() and p.is_file():
                p.unlink()
                removed.append(str(p))
        except Exception:
            logger.warning("reset_learned_state: failed to remove target %r", t, exc_info=True)
            pass
    dirs = []
    if include_replay:
        dirs.append(getattr(cfg, "replay_dir", "data/replay"))
    if include_autoeval:
        dirs.append("outputs/autoeval")
    for d in dirs:
        try:
            p = cfg.resolve(d).resolve()
            if not p.is_relative_to(root):
                skipped.append(str(p))
                continue
            if p.exists() and p.is_dir():
                shutil.rmtree(p)
                removed.append(str(p))
        except Exception:
            logger.warning("reset_learned_state: failed to remove directory %r", d, exc_info=True)
            pass
    cfg.ensure_dirs()
    return {"removed": removed, "skipped_outside_root": skipped, "count": len(removed), "include_replay": include_replay, "include_autoeval": include_autoeval}

def split_plain_training_text(text: str) -> List[str]:
    """Split user-friendly .txt/.md training files into useful samples.

    Supported plain-text styles:
    - one sentence/example per line
    - blank-line separated paragraphs
    - Q/A blocks using markers like "### Frage:" and "### Antwort:"
    - explicit <sample>...</sample> blocks
    """
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    # Explicit sample blocks win.
    if "<sample>" in text and "</sample>" in text:
        parts = []
        for p in text.split("</sample>"):
            p = p.replace("<sample>", "").strip()
            if len(p) > 3:
                parts.append(p)
        if parts:
            return parts

    lower = text.lower()
    qa_markers = ["### frage:", "### prompt:", "### user:", "### benutzer:"]
    if any(m in lower for m in qa_markers):
        import re
        blocks = re.split(r"(?=^###\s*(?:Frage|Prompt|User|Benutzer)\s*:)", text, flags=re.IGNORECASE | re.MULTILINE)
        blocks = [b.strip() for b in blocks if len(b.strip()) > 8]
        if blocks:
            return blocks

    # If it looks like a sentence list, keep each line as a sample.
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 4:
        avg_len = sum(len(x) for x in lines) / max(1, len(lines))
        long_line_ratio = sum(1 for x in lines if len(x) > 280) / max(1, len(lines))
        if avg_len <= 220 and long_line_ratio < 0.25:
            return [ln for ln in lines if len(ln) > 3]

    # Blank-line separated examples/paragraphs.
    import re
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 8]
    if len(paras) >= 2:
        return paras

    return [text]

def extract_texts_from_file(path: Path) -> List[str]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        return []
    if suffix == ".jsonl":
        texts: List[str] = []
        for line in read_text_file(path).splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                logger.warning("extract_texts_from_file: invalid JSONL line in %s", path, exc_info=True)
                txt = line.strip()
                if txt:
                    texts.append(txt)
                continue
            if isinstance(obj, dict):
                extracted = _extract_sft_from_object(obj)
                if extracted:
                    texts.extend(extracted)
                # Unknown schemas are skipped instead of writing raw JSON into
                # the corpus; metadata leakage has caused bad answer formats.
            elif isinstance(obj, str):
                texts.append(obj)
        return [t for t in texts if len(t.strip()) > 3]
    if suffix == ".json":
        raw = read_text_file(path)
        # Prefer parsing the complete document. The previous line-first parser
        # silently discarded valid compact JSON arrays such as [{...}, {...}].
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = None
        else:
            if isinstance(obj, list):
                texts: List[str] = []
                for item in obj:
                    if isinstance(item, dict):
                        texts.extend(_extract_sft_from_object(item))
                    elif isinstance(item, str):
                        texts.append(item)
                return [t for t in texts if len(t.strip()) > 3]
            if isinstance(obj, dict):
                return [t for t in _extract_sft_from_object(obj) if len(t.strip()) > 3]
            if isinstance(obj, str):
                return [obj] if len(obj.strip()) > 3 else []

        # Some exports use JSONL content despite a .json suffix.
        line_texts: List[str] = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except Exception:
                logger.warning("extract_texts_from_file: invalid JSONL-style line in JSON file %s", path, exc_info=True)
                continue
            if isinstance(item, dict):
                line_texts.extend(_extract_sft_from_object(item))
            elif isinstance(item, str):
                line_texts.append(item)
        if line_texts:
            return [t for t in line_texts if len(t.strip()) > 3]
        return split_plain_training_text(raw)
    if suffix == ".csv":
        texts: List[str] = []
        try:
            with path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    lower_keys = {k.lower(): k for k in row.keys() if k}
                    prompt = ""
                    completion = ""
                    if "prompt" in lower_keys and "completion" in lower_keys:
                        prompt = row.get(lower_keys["prompt"], "")
                        completion = row.get(lower_keys["completion"], "")
                    elif "prompt" in lower_keys and "chosen" in lower_keys:
                        prompt = row.get(lower_keys["prompt"], "")
                        completion = row.get(lower_keys["chosen"], "")
                    elif "instruction" in lower_keys and "response" in lower_keys:
                        instr = row.get(lower_keys["instruction"], "")
                        inp = row.get(lower_keys.get("input", ""), "") if "input" in lower_keys else ""
                        prompt = (instr + "\n\n" + inp).strip()
                        completion = row.get(lower_keys["response"], "")
                    elif "question" in lower_keys and "answer" in lower_keys:
                        prompt = row.get(lower_keys["question"], "")
                        completion = row.get(lower_keys["answer"], "")
                    if prompt and completion:
                        sample = _format_chat_sample(prompt, completion)
                        if sample:
                            texts.append(sample)
        except Exception:
            logger.warning("extract_texts_from_file: CSV parse failed for %s; falling back to plain text", path, exc_info=True)
            return split_plain_training_text(read_text_file(path))
        return texts
    if suffix in {".txt", ".md"}:
        return split_plain_training_text(read_text_file(path))
    return [read_text_file(path)]

def chunk_text(text: str, max_chars: int = 1800, overlap: int = 160) -> List[str]:
    text = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").splitlines()).strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        cut = text.rfind("\n", start, end)
        if cut < start + max_chars // 2:
            cut = end
        chunks.append(text[start:cut].strip())
        if cut >= len(text):
            break
        start = max(0, cut - overlap)
    return [c for c in chunks if len(c) > 20]


def collect_chunks(paths: Iterable[Path]) -> List[str]:
    all_chunks: List[str] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            for sub in path.rglob("*"):
                if sub.is_file():
                    for txt in extract_texts_from_file(sub):
                        all_chunks.extend(chunk_text(txt))
        else:
            for txt in extract_texts_from_file(path):
                all_chunks.extend(chunk_text(txt))
    # stable de-duplication
    seen = set()
    unique: List[str] = []
    for ch in all_chunks:
        key = ch.strip()[:512]
        if key and key not in seen:
            seen.add(key)
            unique.append(ch)
    return unique



def _sample_records_to_jsonl(samples: List[str], path: Path, source: str = "training") -> None:
    lines = []
    for text in samples:
        text = (text or "").strip()
        if text:
            lines.append(json.dumps({"text": text, "source": source, "created_at": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False))
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def _load_jsonl_texts(path: Path) -> List[str]:
    texts: List[str] = []
    if not path.exists():
        return texts
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and "text" in obj:
                texts.append(str(obj["text"]))
            else:
                texts.append(str(obj))
        except Exception:
            logger.warning("_load_jsonl_texts: invalid JSON line in %s; using raw line", path, exc_info=True)
            texts.append(line.strip())
    return [t.strip() for t in texts if len(t.strip()) > 3]


def _append_samples_to_corpus(samples: List[str], corpus_path: Path) -> int:
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with corpus_path.open("a", encoding="utf-8") as f:
        for ch in samples:
            ch = (ch or "").strip()
            if not ch:
                continue
            f.write("<sample>\n")
            f.write(ch + "\n")
            f.write("</sample>\n\n")
            count += 1
    return count


def _load_sample_corpus(corpus_path: Path) -> List[str]:
    texts: List[str] = []
    if not corpus_path.exists():
        return texts
    raw = corpus_path.read_text(encoding="utf-8", errors="replace")
    parts = raw.split("</sample>")
    for p in parts:
        p = p.replace("<sample>", "").strip()
        if len(p) > 10:
            texts.append(p)
    return texts


def _dedupe_texts(texts: Iterable[str]) -> List[str]:
    seen = set()
    unique: List[str] = []
    for t in texts:
        k = (t or "").strip()
        if k and k not in seen:
            seen.add(k)
            unique.append(t)
    return unique


def _apply_training_safety_filter(chunks: List[str], cfg: K3QNativeConfig) -> tuple[List[str], int, int]:
    if not bool(getattr(cfg, "training_poison_filter_enabled", True)) or not chunks:
        return chunks, 0, 0
    policy = SafetyPolicy.load(cfg.resolve(cfg.safety_policy_path))
    approved, quarantined, warned = policy.filter_training_chunks(
        chunks,
        profile=getattr(cfg, "product_safety_profile", "normal"),
        live_mode=bool(getattr(cfg, "live_mode", False)),
        quarantine_path=cfg.resolve(getattr(cfg, "training_quarantine_path", "data/quarantine/training_quarantine.jsonl")),
        blocked_content_enabled=bool(getattr(cfg, "blocked_content_enabled", True)),
        prompt_injection_block=bool(getattr(cfg, "prompt_injection_block", True)),
    )
    return approved, quarantined, warned


def _next_replay_train_dir(cfg: K3QNativeConfig) -> Path:
    base = cfg.resolve(getattr(cfg, "replay_dir", "data/replay"))
    base.mkdir(parents=True, exist_ok=True)
    max_n = 0
    for d in base.glob("train_*"):
        if not d.is_dir():
            continue
        try:
            max_n = max(max_n, int(d.name.split("_", 1)[1]))
        except Exception:
            logger.warning("_next_replay_train_dir: invalid replay directory name %s", d, exc_info=True)
            continue
    return base / f"train_{max_n + 1}"


def create_replay_shards_from_last_new(cfg: K3QNativeConfig, consume: bool = True) -> Dict[str, Any]:
    """Archive newly approved user samples into data/replay/train_N/shard_XX.jsonl.

    Replay samples mixed into the current run are not sharded again. This keeps
    replay growth bounded.
    """
    if not bool(getattr(cfg, "replay_enabled", True)):
        return {"enabled": False, "samples": 0, "message": "Replay-Sharding ist deaktiviert."}
    last_path = cfg.resolve(getattr(cfg, "replay_last_new_samples_path", "data/replay/_last_new_samples.jsonl"))
    samples = _load_jsonl_texts(last_path)
    if not samples:
        return {"enabled": True, "samples": 0, "message": "Keine neuen Samples für Replay-Sharding gefunden."}
    shards = max(1, int(getattr(cfg, "replay_shards", 20)))
    train_dir = _next_replay_train_dir(cfg)
    train_dir.mkdir(parents=True, exist_ok=False)
    rnd = random.Random(time.time_ns())
    rnd.shuffle(samples)
    shard_paths: List[str] = []
    for i in range(shards):
        shard_path = train_dir / f"shard_{i + 1:02d}.jsonl"
        part = samples[i::shards]
        _sample_records_to_jsonl(part, shard_path, source=train_dir.name)
        shard_paths.append(str(shard_path))
    manifest = {
        "train_dir": str(train_dir),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "samples": len(samples),
        "shards": shards,
        "source_last_new_samples": str(last_path),
        "note": "Future trainings add random replay samples equal to replay_mix_ratio * new sample count.",
    }
    atomic_write_text(train_dir / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    if consume:
        try:
            last_path.unlink()
        except FileNotFoundError:
            pass
    return {"enabled": True, "samples": len(samples), "train_dir": str(train_dir), "shards": shards, "message": f"Replay-Shards geschrieben: {train_dir} ({len(samples)} Samples / {shards} Shards)."}


def collect_replay_samples(cfg: K3QNativeConfig, new_sample_count: int) -> Dict[str, Any]:
    """Return random replay samples equal to 20% of the new approved sample count.

    The sampler draws from all existing train_N directories when possible. Each
    directory contributes up to replay_max_shards_per_train_dir random shard files
    during the first pass; a second pass fills the target if necessary.
    """
    if not bool(getattr(cfg, "replay_enabled", True)):
        return {"samples": [], "target": 0, "used": 0, "dirs": 0, "message": "Replay deaktiviert."}
    if new_sample_count <= 0:
        return {"samples": [], "target": 0, "used": 0, "dirs": 0, "message": "Keine neuen Samples, daher kein Replay-Mix."}
    ratio = max(0.0, float(getattr(cfg, "replay_mix_ratio", 0.20)))
    target = int(math.ceil(new_sample_count * ratio))
    if target <= 0:
        return {"samples": [], "target": 0, "used": 0, "dirs": 0, "message": "Replay-Ziel ist 0."}
    base = cfg.resolve(getattr(cfg, "replay_dir", "data/replay"))
    dirs = sorted([d for d in base.glob("train_*") if d.is_dir()]) if base.exists() else []
    if not dirs:
        return {"samples": [], "target": target, "used": 0, "dirs": 0, "message": "Noch keine train_N Replay-Verzeichnisse vorhanden."}

    rnd = random.Random(time.time_ns())
    rnd.shuffle(dirs)
    max_shards = max(1, int(getattr(cfg, "replay_max_shards_per_train_dir", 2)))
    chosen: List[str] = []
    accounting: List[Dict[str, Any]] = []
    for d in dirs:
        if len(chosen) >= target:
            break
        shard_files = sorted(d.glob("shard_*.jsonl")) or sorted(d.glob("*.jsonl"))
        rnd.shuffle(shard_files)
        shard_files = shard_files[:max_shards]
        pool: List[str] = []
        for sf in shard_files:
            pool.extend(_load_jsonl_texts(sf))
        if not pool:
            continue
        rnd.shuffle(pool)
        remaining = target - len(chosen)
        per_dir = max(1, math.ceil(target / max(1, len(dirs))))
        take = min(remaining, per_dir, len(pool))
        chosen.extend(pool[:take])
        accounting.append({"dir": d.name, "shards_read": [sf.name for sf in shard_files], "taken": take})
    if len(chosen) < target:
        pool: List[str] = []
        for d in dirs:
            for sf in (sorted(d.glob("shard_*.jsonl")) or sorted(d.glob("*.jsonl"))):
                pool.extend(_load_jsonl_texts(sf))
        rnd.shuffle(pool)
        seen = set(chosen)
        for sample in pool:
            if len(chosen) >= target:
                break
            if sample not in seen:
                chosen.append(sample)
                seen.add(sample)
    unique: List[str] = []
    seen_keys = set()
    for sample in chosen:
        key = sample.strip()[:512]
        if key and key not in seen_keys:
            seen_keys.add(key)
            unique.append(sample)
        if len(unique) >= target:
            break
    return {
        "samples": unique,
        "target": target,
        "used": len(unique),
        "dirs": len(dirs),
        "accounting": accounting,
        "message": f"Replay-Mix: {len(unique)}/{target} Samples aus {len(dirs)} train_N-Verzeichnissen.",
    }

def prepare_files(paths: Iterable[Path], cfg: K3QNativeConfig) -> PrepResult:
    cfg.ensure_dirs()
    paths = list(paths or [])
    train_paths, validation_paths = split_train_validation_paths(paths)
    train_chunks = collect_chunks(train_paths)
    validation_chunks = collect_chunks(validation_paths)
    raw_train_count = len(train_chunks)
    raw_validation_count = len(validation_chunks)
    train_chunks, q_train, w_train = _apply_training_safety_filter(train_chunks, cfg)
    validation_chunks, q_val, w_val = _apply_training_safety_filter(validation_chunks, cfg)
    quarantined = q_train + q_val
    warned = w_train + w_val

    corpus_path = cfg.resolve(cfg.train_corpus_path)
    validation_corpus_path = cfg.resolve(getattr(cfg, "validation_corpus_path", "data/validation_corpus.txt"))
    new_sample_count = len(train_chunks)
    # Save exactly the newly approved user samples for post-training replay sharding.
    _sample_records_to_jsonl(train_chunks, cfg.resolve(getattr(cfg, "replay_last_new_samples_path", "data/replay/_last_new_samples.jsonl")), source="new_upload")

    replay = collect_replay_samples(cfg, new_sample_count)
    replay_samples = list(replay.get("samples", []))
    written_new = _append_samples_to_corpus(train_chunks, corpus_path)
    written_replay = _append_samples_to_corpus(replay_samples, corpus_path)
    written_validation = _append_samples_to_corpus(validation_chunks, validation_corpus_path)

    store = CrystalMemoryStore(
        cfg.resolve(cfg.memory_meta_path),
        cfg.resolve(cfg.memory_vectors_path),
        dim=cfg.crystal_dim,
        max_records=cfg.memory_max_records,
        decay=cfg.memory_decay,
        license_threshold=cfg.memory_license_threshold,
        influence_budget=cfg.memory_influence_budget,
        quarantine_threshold=cfg.memory_quarantine_threshold,
        use_accelerator_search=bool(getattr(cfg, "memory_search_on_accelerator", True)),
        accelerator_device=get_accelerator_info(cfg.prefer_cuda).device,
    )
    added = store.append_texts(train_chunks, source="upload")
    removed = store.consolidate()

    msg = (
        f"Daten vorbereitet.\n"
        f"Erkannte Trainingsdateien: {len(train_paths)}\n"
        f"Erkannte Validation-Dateien: {len(validation_paths)}\n"
        f"Roh-Chunks Training: {raw_train_count}\n"
        f"Roh-Chunks Validation: {raw_validation_count}\n"
        f"Freigegebene Training-Chunks: {len(train_chunks)}\n"
        f"Neue Training-Samples gespeichert: {written_new}\n"
        f"Freigegebene Validation-Chunks: {len(validation_chunks)}\n"
        f"Replay-Mix 20% Ziel: {replay.get('target', 0)}\n"
        f"Replay-Samples ergänzt: {written_replay}\n"
        f"Replay-Quelle: {replay.get('message', '')}\n"
        f"Validation-Samples gespeichert: {written_validation}\n"
        f"Quarantäne: {quarantined}\n"
        f"Safety-Warnungen: {warned}\n"
        f"Kristallspeicher-Einträge hinzugefügt: {added}\n"
        f"Konsolidiert/entfernt: {removed}\n"
        f"Corpus: {corpus_path}\n"
        f"Validation-Corpus: {validation_corpus_path}\n"
        f"Memory-Meta: {cfg.resolve(cfg.memory_meta_path)}\n"
        f"Memory-Vektoren: {cfg.resolve(cfg.memory_vectors_path)}\n"
        f"Nächster Schritt: Training starten oder CrystalGenome-Pack exportieren."
    )
    return PrepResult(msg, len(train_chunks), corpus_path, cfg.resolve(cfg.memory_meta_path))


def load_corpus_texts(cfg: K3QNativeConfig, extra_paths: Optional[Iterable[Path]] = None) -> List[str]:
    corpus = cfg.resolve(cfg.train_corpus_path)
    texts: List[str] = _load_sample_corpus(corpus)
    train_extra, _validation_extra = split_train_validation_paths(list(extra_paths or []))
    texts.extend(collect_chunks(train_extra))
    return _dedupe_texts(texts)


def load_validation_texts(cfg: K3QNativeConfig, extra_paths: Optional[Iterable[Path]] = None) -> List[str]:
    corpus = cfg.resolve(getattr(cfg, "validation_corpus_path", "data/validation_corpus.txt"))
    texts: List[str] = _load_sample_corpus(corpus)
    _train_extra, validation_extra = split_train_validation_paths(list(extra_paths or []))
    texts.extend(collect_chunks(validation_extra))
    return _dedupe_texts(texts)


def export_training_pack(cfg: K3QNativeConfig, extra_paths: Optional[Iterable[Path]] = None) -> PrepResult:
    cfg.ensure_dirs()
    texts = load_corpus_texts(cfg, extra_paths=extra_paths)
    if not texts:
        pack = cfg.resolve(cfg.genome_pack_path)
        return PrepResult("Kein Corpus vorhanden. Bitte zuerst Daten vorbereiten.", 0, cfg.resolve(cfg.train_corpus_path), cfg.resolve(cfg.memory_meta_path), pack)
    pack = cfg.resolve(cfg.genome_pack_path)
    count = export_genome_pack(texts, pack, dim=cfg.crystal_dim, source="corpus")
    msg = (
        f"CrystalGenome-Pack exportiert.\n"
        f"Genome-Einträge: {count}\n"
        f"Pfad: {pack}\n"
        f"Enthält Ziel/Constraint/Risiko/Falsifier/Repair-Gene + Vektoren."
    )
    return PrepResult(msg, count, cfg.resolve(cfg.train_corpus_path), cfg.resolve(cfg.memory_meta_path), pack)


class K3QCrystalDataset(Dataset):
    """Native K3Q SFT/pretraining dataset.

    Chat/SFT samples train only assistant spans. Plain text is wrapped as a
    short German assistant answer. This stays fully native: no HF, no LoRA,
    no external model.
    """

    def __init__(
        self,
        texts: List[str],
        cfg: K3QNativeConfig,
        tokenizer: Optional[ByteTokenizer] = None,
        mode: str = "sft",
        tensor_device: str = "cpu",
    ) -> None:
        self.texts = [t.strip() for t in texts if t and len(t.strip()) > 10]
        self.cfg = cfg
        self.tokenizer = tokenizer or ByteTokenizer()
        self.mode = _normalize_train_mode(mode)
        self.tensor_device = tensor_device if tensor_device == "cuda" else "cpu"
        self._cache_size = max(0, int(getattr(cfg, "training_item_cache_size", 0) or 0))
        self._cache: OrderedDict[int, Dict[str, torch.Tensor]] = OrderedDict()

    def __len__(self) -> int:
        return max(0, len(self.texts))

    def _max_sequence_len(self) -> int:
        configured = int(getattr(self.cfg, "training_max_seq_len", 0) or 0)
        runtime_max = max(2, int(self.cfg.max_seq_len))
        if configured <= 0:
            return runtime_max
        return max(2, min(runtime_max, configured))

    def _wrap_text(self, text: str) -> str:
        raw = (text or "").strip()
        # If the sample is already a clean chat/SFT sequence, do not wrap it again.
        # The old v1.4.3 behavior duplicated `assistant:` labels and caused the
        # generator to leak training format. This path preserves exactly one
        # `user:` -> `assistant:` boundary.
        looks_chat = "assistant:" in raw.lower() and ("user:" in raw.lower() or "benutzer:" in raw.lower())
        if looks_chat:
            base = raw
        elif "### frage:" in raw.lower() and "### antwort:" in raw.lower():
            # Convert common German QA blocks to the same chat template.
            import re
            q = re.split(r"###\s*Antwort\s*:", raw, flags=re.IGNORECASE, maxsplit=1)
            left = q[0]
            ans = q[1] if len(q) > 1 else ""
            prompt = re.sub(r"###\s*(Frage|Prompt|User|Benutzer)\s*:", "", left, flags=re.IGNORECASE).strip()
            base = _format_chat_sample(prompt, ans.strip()) or raw
        else:
            # Plain sentence/document sample: train as a direct German response.
            base = _format_chat_sample("Antworte auf Deutsch kurz und natürlich.", raw) or raw

        if self.mode == "antiphase":
            # Antiphase is now a small auxiliary pattern, not the dominant answer
            # template. It trains the model to detect risk without forcing every
            # answer to begin with "Antiphase:".
            return (
                f"user: Prüfe diese Antwort kurz auf Risiko und Reparaturbedarf.\n{base}\n"
                "assistant: Risiko: mögliche Ungenauigkeit. Reparatur: vorsichtig formulieren und bei Bedarf prüfen.\n"
            )
        if self.mode == "repair":
            return (
                f"user: Verbessere die folgende Probe zu einer klaren deutschen Antwort.\n{base}\n"
                "assistant: Die Antwort sollte klar, kurz und ohne Metadaten formuliert sein.\n"
            )
        return base + "\n"

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        cache_key = idx % len(self.texts)
        if self._cache_size > 0:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return cached
        raw = self.texts[cache_key]
        text = self._wrap_text(raw)
        ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
        max_len = self._max_sequence_len()
        target_mask = _assistant_target_mask(text)
        target_weights = _assistant_target_weights(
            text,
            prefix_bytes=int(getattr(self.cfg, "sft_answer_prefix_bytes", 96) or 96),
            prefix_weight=float(getattr(self.cfg, "sft_answer_prefix_weight", 3.0) or 3.0),
        )
        ids, target_mask, target_weights = _crop_training_window(ids, target_mask, target_weights, max_len)
        if len(ids) < 2:
            ids = [self.tokenizer.bos_id, self.tokenizer.eos_id]
            target_mask = [True]
            target_weights = [1.0]
        x = ids[:-1]
        y_raw = ids[1:]
        label_mask = target_mask[: len(y_raw)]
        label_weights = target_weights[: len(y_raw)]
        y = [tok if i < len(label_mask) and label_mask[i] else -100 for i, tok in enumerate(y_raw)]
        yw = [float(label_weights[i]) if i < len(label_mask) and label_mask[i] else 0.0 for i in range(len(y_raw))]
        first_target = next((i for i, keep in enumerate(label_mask) if keep), len(x) - 1)
        prompt_mask = [1.0 if i <= first_target and tok != 0 else 0.0 for i, tok in enumerate(x)]
        # Keep samples variable-length. Padding every short sample to max_seq_len
        # made the recurrent byte model execute hundreds of useless time steps.
        x = x[:max_len]
        y = y[:max_len]
        yw = yw[:max_len]
        prompt_mask = prompt_mask[:max_len]
        crystal_source = _crystal_conditioning_text(text) if self.mode == "sft" else raw
        training_slots = int(getattr(self.cfg, "training_crystal_slots", 128) or 128)
        training_cycles = int(getattr(self.cfg, "training_crystal_cycles", 2) or 2)
        graph = build_crystal_from_texts(
            [crystal_source],
            max_nodes=max(8, min(self.cfg.crystal_slots, training_slots)),
            cycles=max(1, min(self.cfg.crystal_cycles, training_cycles)),
        )
        if self.mode == "antiphase":
            graph.add_node("Antiphase-Training: Suche stärkste Falsifikation und senke Overclaim-Konfidenz.", "prüfung", 0.75, 0.82, "train", trust=0.82)
            graph.relax(cycles=1)
        elif self.mode == "repair":
            graph.add_node("Repair-Training: Zerlege unsichere Behauptungen in prüfbare Teilknoten.", "formal", 0.72, 0.74, "train", trust=0.78)
            graph.relax(cycles=1)
        ct = graph.tensor(
            self.cfg.crystal_dim,
            self.cfg.slot_dim,
            self.cfg.tensor_slots,
            text_bytes=int(getattr(self.cfg, "crystal_text_bytes", 96) or 96),
        )
        device = self.tensor_device
        gv, slots, mask, meta = ct.as_torch(device)
        node_ids, node_text_mask = ct.node_text_as_torch(device)
        item = {
            "input_ids": torch.tensor(x, dtype=torch.long, device=device),
            "targets": torch.tensor(y, dtype=torch.long, device=device),
            "target_weights": torch.tensor(yw, dtype=torch.float, device=device),
            "prompt_mask": torch.tensor(prompt_mask, dtype=torch.float, device=device),
            "global_vec": gv.squeeze(0).float(),
            "slots": slots.squeeze(0).float(),
            "mask": mask.squeeze(0).float(),
            "meta": meta.squeeze(0).float(),
            "node_ids": node_ids.squeeze(0).long(),
            "node_text_mask": node_text_mask.squeeze(0).float(),
        }
        if self._cache_size > 0:
            self._cache[cache_key] = item
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return item


def _collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not batch:
        raise ValueError("Leerer Trainingsbatch.")
    sequence_padding = {
        "input_ids": 0,
        "targets": -100,
        "target_weights": 0.0,
        "prompt_mask": 0.0,
    }
    result: Dict[str, torch.Tensor] = {}
    for key in batch[0].keys():
        values = [item[key] for item in batch]
        if key not in sequence_padding:
            result[key] = torch.stack(values, dim=0)
            continue
        max_length = max(int(value.shape[0]) for value in values)
        padded = []
        for value in values:
            missing = max_length - int(value.shape[0])
            if missing > 0:
                value = torch.nn.functional.pad(value, (0, missing), value=sequence_padding[key])
            padded.append(value)
        result[key] = torch.stack(padded, dim=0)
    return result


def _status_path(cfg: K3QNativeConfig) -> Path:
    return cfg.resolve("outputs/training_status.json")


def _log_path(cfg: K3QNativeConfig) -> Path:
    return cfg.resolve("outputs/logs/training_log.jsonl")


def read_training_status(cfg: K3QNativeConfig) -> Dict[str, Any]:
    path = _status_path(cfg)
    if not path.exists():
        return {"state": "idle", "trained_steps": 0, "message": "Noch kein Training gestartet."}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("read_training_status: failed to read %s", path, exc_info=True)
        return {"state": "unknown", "trained_steps": 0, "message": "Status konnte nicht gelesen werden."}


def _write_status(cfg: K3QNativeConfig, **data: Any) -> None:
    path = _status_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = read_training_status(cfg)
    if data.get("state") in {"running", "prepare", "training"} and data.get("trained_steps", None) in {0, None}:
        for key in ["loss", "eval_loss", "steps_per_second", "samples_per_second", "eta_seconds"]:
            old.pop(key, None)
    old.update(data)
    old["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_text(path, json.dumps(old, indent=2, ensure_ascii=False))


def _append_log(cfg: K3QNativeConfig, **data: Any) -> None:
    p = _log_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    data["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def _device(cfg: K3QNativeConfig) -> str:
    return get_accelerator_info(cfg.prefer_cuda).device


def _tensor_pipeline_device(cfg: K3QNativeConfig, device: str) -> str:
    # Crystal features originate as NumPy arrays on the CPU. Moving four tiny
    # tensors per sample to CUDA inside __getitem__ serialized the input path.
    # Keep samples on CPU, collate first, pin the batch and transfer once.
    return "cpu"


def _auto_loader_workers() -> int:
    return min(4, max(1, (os.cpu_count() or 1) // 2))


def _windows_loader_worker_safe_default() -> bool:
    return os.name == "nt"


def _loader_worker_count(cfg: K3QNativeConfig, *, attr: str, device: str, dataset_size: int, batch_size: int) -> int:
    configured = int(getattr(cfg, attr, -1) or 0)
    if configured >= 0:
        return configured
    if device != "cuda":
        return 0
    if _windows_loader_worker_safe_default():
        return 0
    if dataset_size < max(64, batch_size * 8):
        return 0
    return _auto_loader_workers()


def _loader_kwargs(*, num_workers: int, pin_memory: bool) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "num_workers": max(0, int(num_workers)),
        "pin_memory": bool(pin_memory),
    }
    if kwargs["num_workers"] > 0:
        kwargs["persistent_workers"] = not _windows_loader_worker_safe_default()
        kwargs["prefetch_factor"] = 1 if _windows_loader_worker_safe_default() else 2
    return kwargs


def _accumulation_steps(cfg: K3QNativeConfig, batch_size: int) -> int:
    target = int(getattr(cfg, "training_target_effective_batch_size", 0) or 0)
    if target <= 0:
        return 1
    return max(1, target // max(1, int(batch_size)))


def _load_or_new_model(cfg: K3QNativeConfig, device: str) -> tuple[FractalCrystalLM, Dict[str, Any]]:
    ckpt = cfg.resolve(cfg.active_checkpoint)
    if ckpt.exists():
        try:
            model, meta = load_checkpoint(ckpt, cfg, map_location=device)
            return model.to(device), meta
        except Exception as exc:
            logger.exception("_load_or_new_model: checkpoint load failed for %s", ckpt)
            backup = ckpt.with_suffix(ckpt.suffix + f".failed_load_{int(time.time())}.bak")
            backup_msg = ""
            try:
                shutil.copy2(ckpt, backup)
                backup_msg = str(backup)
            except Exception as backup_exc:
                logger.warning("_load_or_new_model: checkpoint backup failed for %s", ckpt, exc_info=True)
                backup_msg = f"Backup fehlgeschlagen: {backup_exc}"
            return FractalCrystalLM(cfg).to(device), {
                "trained_steps": 0,
                "created": time.time(),
                "checkpoint_load_error": str(exc),
                "checkpoint_backup": backup_msg,
            }
    return FractalCrystalLM(cfg).to(device), {"trained_steps": 0, "created": time.time()}


def _eval_indices(size: int, limit: int) -> List[int]:
    if size <= 0 or limit <= 0:
        return []
    if size <= limit:
        return list(range(size))
    if limit == 1:
        return [0]
    return sorted({round(i * (size - 1) / (limit - 1)) for i in range(limit)})


def _mini_eval_loss(model: FractalCrystalLM, dataset: K3QCrystalDataset, cfg: K3QNativeConfig, device: str, limit: Optional[int] = None) -> float:
    if len(dataset) == 0:
        return 0.0
    sample_limit = int(limit or getattr(cfg, "training_eval_samples", 0) or getattr(cfg, "native_eval_samples", 64) or 64)
    indices = _eval_indices(len(dataset), sample_limit)
    if not indices:
        return 0.0
    eval_batch_size = max(1, int(getattr(cfg, "training_eval_batch_size", 16) or 16))
    pin_memory = device == "cuda" and dataset.tensor_device == "cpu"
    eval_workers = _loader_worker_count(
        cfg,
        attr="training_eval_num_workers",
        device=device,
        dataset_size=len(indices),
        batch_size=eval_batch_size,
    )
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=_collate,
        drop_last=False,
        **_loader_kwargs(num_workers=eval_workers, pin_memory=pin_memory),
    )
    amp_enabled = device == "cuda" and bool(cfg.mixed_precision)
    model.eval()
    weighted_loss = 0.0
    weighted_samples = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                out = model(
                    batch["input_ids"],
                    batch["global_vec"],
                    batch["slots"],
                    batch["mask"],
                    batch["meta"],
                    node_ids=batch.get("node_ids"),
                    node_text_mask=batch.get("node_text_mask"),
                    targets=batch["targets"],
                    target_weights=batch.get("target_weights"),
                    prompt_mask=batch.get("prompt_mask"),
                )
            loss = float(out["loss"].detach().cpu())
            if math.isfinite(loss):
                batch_size = int(batch["input_ids"].shape[0])
                weighted_loss += loss * batch_size
                weighted_samples += batch_size
    model.train()
    return weighted_loss / max(1, weighted_samples)


def train_native(
    cfg: K3QNativeConfig,
    extra_paths: Optional[Iterable[Path]] = None,
    max_steps: Optional[int] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    mode: str = "sft",
    resume: bool = True,
    archive_replay: bool = True,
) -> TrainResult:
    """Run the native K3Q training loop.

    The loop targets local hardware and bounded project training runs.
    """
    cfg.ensure_dirs()
    mode = _normalize_train_mode(mode)
    texts = load_corpus_texts(cfg, extra_paths=extra_paths)
    validation_texts = load_validation_texts(cfg, extra_paths=extra_paths)
    texts, _q_train, _w_train = _apply_training_safety_filter(texts, cfg)
    validation_texts, _q_val, _w_val = _apply_training_safety_filter(validation_texts, cfg)
    if not texts:
        return TrainResult("Kein Trainingscorpus vorhanden oder alle Samples wurden von der lokalen Safety-Policy quarantänisiert.", cfg.resolve(cfg.active_checkpoint), 0, 0.0, 0.0)
    export_training_pack(cfg)
    device = _device(cfg)
    tensor_device = _tensor_pipeline_device(cfg, device)
    tokenizer = ByteTokenizer()
    dataset = K3QCrystalDataset(texts, cfg, tokenizer, mode=mode, tensor_device=tensor_device)
    if len(dataset) == 0:
        return TrainResult("Keine gültigen Trainingsbeispiele nach Filterung.", cfg.resolve(cfg.active_checkpoint), 0, 0.0, 0.0)
    eval_dataset = dataset
    eval_source = "training-sample"
    if validation_texts:
        candidate_eval_dataset = K3QCrystalDataset(validation_texts, cfg, tokenizer, mode=mode, tensor_device=tensor_device)
        if len(candidate_eval_dataset) > 0:
            eval_dataset = candidate_eval_dataset
            eval_source = "validation"

    steps_goal = int(max_steps or cfg.max_train_steps)
    num_epochs = int(epochs or cfg.epochs)
    bs = max(1, int(batch_size or cfg.batch_size))
    lr = float(learning_rate or cfg.learning_rate)
    if steps_goal <= 0:
        raise ValueError("max_steps muss größer als 0 sein.")
    if num_epochs <= 0:
        raise ValueError("epochs muss größer als 0 sein.")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("learning_rate muss eine positive endliche Zahl sein.")

    model, meta = _load_or_new_model(cfg, device)
    # Missing/unexpected keys from a compatibility load are useful diagnostics
    # before training. After a successful save the current model state is whole,
    # so stale incompatibility notes would only confuse readiness reports.
    meta.pop("checkpoint_missing_keys", None)
    meta.pop("checkpoint_unexpected_keys", None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    optimizer_restored = False
    checkpoint_path = cfg.resolve(cfg.active_checkpoint)
    if resume and checkpoint_path.exists() and not meta.get("checkpoint_load_error"):
        try:
            saved_optimizer = load_optimizer_state(checkpoint_path, map_location=device)
            if saved_optimizer is not None:
                optimizer.load_state_dict(saved_optimizer)
                # The caller's current schedule remains authoritative.
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer_restored = True
        except (OSError, RuntimeError, TypeError, ValueError):
            optimizer_restored = False
    meta["optimizer_restored"] = optimizer_restored
    amp_enabled = device == "cuda" and bool(cfg.mixed_precision)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    pin_memory = device == "cuda" and tensor_device == "cpu"
    train_workers = _loader_worker_count(cfg, attr="training_num_workers", device=device, dataset_size=len(dataset), batch_size=bs)
    loader = DataLoader(
        dataset,
        batch_size=bs,
        shuffle=True,
        collate_fn=_collate,
        drop_last=False,
        **_loader_kwargs(num_workers=train_workers, pin_memory=pin_memory),
    )
    accumulation_steps = _accumulation_steps(cfg, bs)

    start_steps = int(meta.get("trained_steps", 0) or 0) if resume else 0
    optimizer_steps = int(meta.get("optimizer_steps", 0) or 0) if resume else 0
    trained = start_steps
    last_loss = 0.0
    last_loss_tensor: Optional[torch.Tensor] = None
    started = time.perf_counter()
    _write_status(cfg, state="running", mode=mode, message="Training läuft", trained_steps=trained, total_goal=start_steps + steps_goal)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    pending_micro_steps = 0

    def apply_optimizer_step() -> None:
        nonlocal optimizer_steps, pending_micro_steps
        if pending_micro_steps <= 0:
            return
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
            scaler.step(optimizer)
            scaler.update()
        else:
            clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps += 1
        pending_micro_steps = 0

    def current_loss_value() -> float:
        nonlocal last_loss
        if last_loss_tensor is not None:
            last_loss = float(last_loss_tensor.detach().float().cpu())
        return last_loss

    for ep in range(num_epochs):
        for batch in loader:
            if trained - start_steps >= steps_goal:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                out = model(
                    batch["input_ids"],
                    batch["global_vec"],
                    batch["slots"],
                    batch["mask"],
                    batch["meta"],
                    node_ids=batch.get("node_ids"),
                    node_text_mask=batch.get("node_text_mask"),
                    targets=batch["targets"],
                    target_weights=batch.get("target_weights"),
                    prompt_mask=batch.get("prompt_mask"),
                )
                loss = out["loss"]
                # Antiphase surrogate: discourage overconfident spikes when mode asks for falsification.
                if mode in {"antiphase", "repair", "auto"}:
                    logits = out["logits"]
                    probs = torch.softmax(logits, dim=-1)
                    entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()
                    target_entropy = math.log(min(cfg.vocab_size, 96)) * 0.35
                    loss = loss + 0.002 * torch.relu(torch.tensor(target_entropy, device=device) - entropy)
            raw_loss = loss
            loss = loss / accumulation_steps
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            pending_micro_steps += 1
            trained += 1
            last_loss_tensor = raw_loss.detach()
            finished_goal = trained - start_steps >= steps_goal
            should_save = trained % max(1, int(cfg.save_every_steps)) == 0 and not finished_goal
            if pending_micro_steps >= accumulation_steps or finished_goal or should_save:
                apply_optimizer_step()
            if should_save:
                loss_value = current_loss_value()
                completed_steps = trained - start_steps
                step_elapsed = max(1e-9, time.perf_counter() - started)
                steps_per_second = completed_steps / step_elapsed
                samples_per_second = completed_steps * bs / step_elapsed
                remaining_seconds = max(0, steps_goal - completed_steps) / max(steps_per_second, 1e-9)
                meta.update({
                    "trained_steps": trained,
                    "mode": mode,
                    "last_loss": loss_value,
                    "samples": len(dataset),
                    "learning_rate": lr,
                    "batch_size": bs,
                    "target_effective_batch_size": bs * accumulation_steps,
                    "gradient_accumulation_steps": accumulation_steps,
                    "optimizer_steps": optimizer_steps,
                    "data_loader_workers": train_workers,
                    "device": device,
                    "tensor_device": tensor_device,
                    "mixed_precision": amp_enabled,
                    "version": cfg.version,
                    "steps_per_second": steps_per_second,
                    "samples_per_second": samples_per_second,
                })
                save_checkpoint(cfg.resolve(cfg.active_checkpoint), model, cfg, meta=meta, optimizer_state=optimizer.state_dict())
                _append_log(cfg, step=trained, loss=loss_value, mode=mode, epoch=ep)
                _write_status(
                    cfg,
                    state="running",
                    mode=mode,
                    message="Checkpoint gespeichert",
                    trained_steps=trained,
                    loss=loss_value,
                    steps_per_second=steps_per_second,
                    samples_per_second=samples_per_second,
                    eta_seconds=remaining_seconds,
                )
        if trained - start_steps >= steps_goal:
            break
    apply_optimizer_step()

    train_elapsed = time.perf_counter() - started
    completed_steps = max(0, trained - start_steps)
    train_steps_per_second = completed_steps / max(train_elapsed, 1e-9)
    train_samples_per_second = completed_steps * bs / max(train_elapsed, 1e-9)
    last_loss = current_loss_value()
    eval_loss = _mini_eval_loss(model, eval_dataset, cfg, device)
    elapsed = time.perf_counter() - started
    steps_per_second = completed_steps / max(elapsed, 1e-9)
    samples_per_second = completed_steps * bs / max(elapsed, 1e-9)
    meta.update({
        "trained_steps": trained,
        "mode": mode,
        "last_loss": last_loss,
        "eval_loss": eval_loss,
        "eval_source": eval_source,
        "eval_samples": len(eval_dataset),
        "samples": len(dataset),
        "learning_rate": lr,
        "batch_size": bs,
        "target_effective_batch_size": bs * accumulation_steps,
        "gradient_accumulation_steps": accumulation_steps,
        "optimizer_steps": optimizer_steps,
        "data_loader_workers": train_workers,
        "device": device,
        "tensor_device": tensor_device,
        "mixed_precision": amp_enabled,
        "train_elapsed_sec": train_elapsed,
        "train_steps_per_second": train_steps_per_second,
        "train_samples_per_second": train_samples_per_second,
        "total_elapsed_sec": elapsed,
        "steps_per_second": steps_per_second,
        "samples_per_second": samples_per_second,
        "finished_at": time.time(),
        "version": cfg.version,
    })
    save_checkpoint(cfg.resolve(cfg.active_checkpoint), model, cfg, meta=meta, optimizer_state=optimizer.state_dict())
    score = 1.0 / (1.0 + max(0.0, eval_loss)) if eval_loss else 0.0
    replay_archive = create_replay_shards_from_last_new(cfg) if archive_replay else {"message": "Replay-Sharding wird nach der Auto-Pipeline ausgeführt."}
    readiness_gate = float(getattr(cfg, "native_eval_loss_gate", 2.20) or 0.0)
    readiness_note = ""
    if readiness_gate > 0.0 and eval_loss > readiness_gate:
        readiness_note = (
            f"Native Readiness: WARNUNG - Mini-Eval-Loss {eval_loss:.4f} liegt über dem Gate {readiness_gate:.4f}; "
            "Chat nutzt Bootstrap, bis der Checkpoint stabiler ist.\n"
        )
    checkpoint_warning = ""
    if meta.get("checkpoint_load_error"):
        checkpoint_warning = (
            "Checkpoint Load: WARNUNG - vorhandener Checkpoint konnte nicht geladen werden; "
            f"neues Modell gestartet. Fehler: {meta.get('checkpoint_load_error')}. "
            f"Backup: {meta.get('checkpoint_backup', 'n/a')}\n"
        )
    message = (
        f"Training abgeschlossen.\n"
        f"Modus: {mode}\n"
        f"Samples gesamt im Trainingslauf: {len(dataset)}\n"
        f"Replay-Sharding: {replay_archive.get('message', '')}\n"
        f"Neue Schritte: {trained - start_steps}\n"
        f"Gesamtschritte: {trained}\n"
        f"Letzter Loss: {last_loss:.4f}\n"
        f"Mini-Eval-Quelle: {eval_source} ({len(eval_dataset)} Samples)\n"
        f"Mini-Eval-Loss: {eval_loss:.4f}\n"
        f"Device: {device}; Tensor-Pipeline: {tensor_device}; AMP: {amp_enabled}\n"
        f"DataLoader-Workers: {train_workers}; GradAccum: {accumulation_steps}; Effektiver Batch: {bs * accumulation_steps}\n"
        f"{readiness_note}"
        f"{checkpoint_warning}"
        f"Checkpoint: {cfg.resolve(cfg.active_checkpoint)}\n"
        f"Training-Kern: {train_elapsed:.1f}s; Durchsatz: {train_steps_per_second:.2f} Steps/s, ca. {train_samples_per_second:.1f} Samples/s\n"
        f"Gesamt inkl. Mini-Eval: {elapsed:.1f}s; Durchsatz: {steps_per_second:.2f} Steps/s, ca. {samples_per_second:.1f} Samples/s"
    )
    _write_status(cfg, state="done", mode=mode, message=message, trained_steps=trained, loss=last_loss, eval_loss=eval_loss)
    return TrainResult(message, cfg.resolve(cfg.active_checkpoint), trained, last_loss, score)


def auto_prepare_and_train(
    paths: Iterable[Path],
    cfg: K3QNativeConfig,
    max_steps: Optional[int] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    mode: str = "auto",
) -> TrainResult:
    paths = list(paths or [])
    prep_msg = ""
    if paths:
        prep = prepare_files(paths, cfg)
        prep_msg = prep.message + "\n\n"
    # Auto mode is clean SFT by default. Antiphase can be enabled
    # explicitly via cfg.auto_antiphase_ratio, but it should not be the final
    # shape learned by a small byte-level generator unless the user asks for it.
    steps = int(max_steps or cfg.max_train_steps)
    anti_ratio = max(0.0, min(0.25, float(getattr(cfg, "auto_antiphase_ratio", 0.0) or 0.0)))
    if mode == "auto" and steps >= 20 and anti_ratio > 0.0:
        anti = max(0, int(round(steps * anti_ratio)))
        pre = max(1, steps - anti)
        r1 = train_native(cfg, max_steps=pre, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, mode="sft", archive_replay=False)
        if anti > 0:
            r2 = train_native(cfg, max_steps=anti, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, mode="antiphase", archive_replay=True)
            msg = prep_msg + "Auto-Pipeline ausgeführt.\n\n--- Phase 1: Clean SFT ---\n" + r1.message + "\n\n--- Phase 2: Kleine Antiphase-Stabilisierung ---\n" + r2.message
            return TrainResult(msg, r2.checkpoint_path, r2.trained_steps, r2.loss, r2.eval_score)
        r1.message = prep_msg + "Auto-Pipeline ausgeführt.\n\n--- Clean SFT ---\n" + r1.message
        return r1
    r = train_native(cfg, max_steps=steps, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, mode=("sft" if mode == "auto" else mode))
    r.message = prep_msg + r.message
    return r

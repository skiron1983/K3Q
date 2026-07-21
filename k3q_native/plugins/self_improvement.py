from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from hashlib import blake2b
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time

from ..config import K3QNativeConfig
from ..crystal import CrystalGraph, build_crystal_from_texts, split_terms
from ..training import load_validation_texts, train_native


_SPACE_RE = re.compile(r"\s+")


def _now() -> float:
    return time.time()


def _timestamp(ts: Optional[float] = None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(_now() if ts is None else ts))


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(value)))


def _stable_id(*parts: str, prefix: str = "thought") -> str:
    h = blake2b(digest_size=10)
    for part in parts:
        h.update(str(part).encode("utf-8", errors="ignore"))
        h.update(b"\0")
    return f"{prefix}_{h.hexdigest()}"


def _append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return obj if isinstance(obj, dict) else {}


def _read_tail_jsonl(path: Path, limit: int = 5) -> List[Dict[str, Any]]:
    if not path.exists() or limit <= 0:
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    for line in reversed(lines):
        if len(out) >= limit:
            break
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return list(reversed(out))


def _cfg_float(cfg: K3QNativeConfig, name: str, default: float) -> float:
    value = getattr(cfg, name, default)
    if value is None or value == "":
        return float(default)
    try:
        return float(value)
    except Exception:
        return float(default)


def _cfg_int(cfg: K3QNativeConfig, name: str, default: int) -> int:
    value = getattr(cfg, name, default)
    if value is None or value == "":
        return int(default)
    try:
        return int(value)
    except Exception:
        return int(default)


def _content_terms(*texts: str, limit: int = 160) -> List[str]:
    counts: Dict[str, int] = {}
    order: List[str] = []
    for text in texts:
        for term in split_terms(text or ""):
            term = term.strip().lower()
            if len(term) < 3 or term.isdigit():
                continue
            if term not in counts:
                order.append(term)
            counts[term] = counts.get(term, 0) + 1
    ranked = sorted(order, key=lambda t: (-counts.get(t, 0), order.index(t)))
    return ranked[:limit]


@dataclass
class ThoughtRecord:
    id: str
    created_at: str
    trigger: str
    thought: str
    terms: List[str]
    scores: Dict[str, float]
    action: str
    accepted: bool
    reasons: List[str] = field(default_factory=list)
    source: str = "self_improvement_plugin"


@dataclass
class SelfImprovementReport:
    enabled: bool
    mode: str
    ran: bool = False
    generated: int = 0
    accepted: int = 0
    queued: int = 0
    executed_prompts: int = 0
    latest_id: str = ""
    action: str = "disabled"
    notes: List[str] = field(default_factory=list)

    def as_markdown(self) -> str:
        lines = [
            "# SelfImprovement Plugin",
            f"- Aktiv: `{self.enabled}`",
            f"- Modus: `{self.mode}`",
            f"- Zyklus gelaufen: `{self.ran}`",
            f"- Gedanken erzeugt: `{self.generated}`",
            f"- Akzeptiert: `{self.accepted}`",
            f"- Queue-Eintraege: `{self.queued}`",
            f"- Interne Prompts ausgeführt: `{self.executed_prompts}`",
            f"- Letzte Aktion: `{self.action}`",
        ]
        if self.latest_id:
            lines.append(f"- Letzter Gedanke: `{self.latest_id}`")
        if self.notes:
            lines.append("")
            lines.append("## Notizen")
            for note in self.notes[:8]:
                lines.append(f"- {note}")
        return "\n".join(lines)


@dataclass
class SelfTrainingReport:
    enabled: bool
    allowed: bool
    attempted: int = 0
    accepted: int = 0
    rejected: int = 0
    skipped: int = 0
    restored: bool = False
    eval_loss_before: Optional[float] = None
    eval_loss_after: Optional[float] = None
    artifact_dir: str = ""
    notes: List[str] = field(default_factory=list)

    def as_markdown(self) -> str:
        lines = [
            "# SelfImprovement Self-Training",
            f"- Plugin aktiv: `{self.enabled}`",
            f"- Selbsttraining erlaubt: `{self.allowed}`",
            f"- Versucht: `{self.attempted}`",
            f"- Akzeptiert: `{self.accepted}`",
            f"- Verworfen: `{self.rejected}`",
            f"- Uebersprungen: `{self.skipped}`",
            f"- Rollback: `{self.restored}`",
            f"- Eval vorher: `{self.eval_loss_before if self.eval_loss_before is not None else 'n/a'}`",
            f"- Eval danach: `{self.eval_loss_after if self.eval_loss_after is not None else 'n/a'}`",
        ]
        if self.artifact_dir:
            lines.append(f"- Artefakte: `{self.artifact_dir}`")
        if self.notes:
            lines.extend(["", "## Notizen"])
            for note in self.notes[:12]:
                lines.append(f"- {note}")
        return "\n".join(lines)


class SelfImprovementPlugin:
    """Optional, isolated self-generated learning-prompt loop.

    The native model writes each concrete learning prompt itself. A fixed
    protocol only defines the output contract; a separate gate decides whether
    that model-written prompt is useful and safe enough for an allowlisted action.
    """

    def __init__(self, cfg: K3QNativeConfig) -> None:
        self.cfg = cfg
        self.store_path = cfg.resolve(getattr(cfg, "self_improvement_store_path", "data/plugins/self_improvement/thoughts.jsonl"))
        self.state_path = cfg.resolve(getattr(cfg, "self_improvement_state_path", "data/plugins/self_improvement/state.json"))
        self.queue_path = cfg.resolve(getattr(cfg, "self_improvement_queue_path", "data/plugins/self_improvement/learning_queue.jsonl"))
        self.verified_queue_path = cfg.resolve(getattr(cfg, "self_improvement_verified_queue_path", "data/wiki_missing_knowledge_candidates.jsonl"))
        self.lookup_history_path = cfg.resolve(getattr(cfg, "self_improvement_lookup_history_path", "data/plugins/self_improvement/source_lookup_history.jsonl"))
        self.reward_history_path = cfg.resolve(getattr(cfg, "self_improvement_reward_history_path", "data/plugins/self_improvement/reward_history.jsonl"))
        self.benchmark_path = cfg.resolve(getattr(cfg, "self_improvement_benchmark_path", "data/plugins/self_improvement/self_model_benchmark.json"))
        self.training_history_path = cfg.resolve(getattr(cfg, "self_improvement_training_history_path", "data/plugins/self_improvement/training_history.jsonl"))
        self.state: Dict[str, Any] = _read_json(self.state_path)

    @property
    def enabled(self) -> bool:
        return bool(getattr(self.cfg, "self_improvement_plugin_enabled", False)) and self.mode != "off"

    @property
    def mode(self) -> str:
        mode = str(getattr(self.cfg, "self_improvement_mode", "observe") or "observe").strip().lower()
        return mode if mode in {"off", "observe", "queue", "learn"} else "observe"

    def describe(self) -> str:
        status = "aktiv" if self.enabled else "aus"
        return (
            "SelfImprovementPlugin: "
            f"{status}, mode={self.mode}, interval={_cfg_int(self.cfg, 'self_improvement_interval_seconds', 60)}s, "
            f"source_lookup={bool(getattr(self.cfg, 'self_improvement_allow_source_lookup', False))}, "
            f"self_training={bool(getattr(self.cfg, 'self_improvement_allow_self_training', False))}"
        )

    def status_markdown(self) -> str:
        self.state = _read_json(self.state_path)
        lines = [
            "# SelfImprovement Plugin",
            f"- Aktiv: `{self.enabled}`",
            f"- Modus: `{self.mode}`",
            f"- Store: `{self.store_path}`",
            f"- Queue: `{self.queue_path}`",
            f"- Letzter Zyklus: `{self.state.get('last_tick_at', 'nie')}`",
            f"- Gedanken gesamt: `{self.state.get('total_thoughts', 0)}`",
            f"- Akzeptiert gesamt: `{self.state.get('accepted_thoughts', 0)}`",
            f"- Queue gesamt: `{self.state.get('queued_actions', 0)}`",
            f"- Verifizierte Queue: `{self.verified_queue_path}`",
            f"- Lookup-Historie: `{self.lookup_history_path}`",
            f"- Reward-Historie: `{self.reward_history_path}`",
            f"- Selbstmodell-Benchmark: `{self.benchmark_path}`",
            f"- Training-Historie: `{self.training_history_path}`",
        ]
        rewards = self.state.get("term_rewards") or {}
        if isinstance(rewards, dict) and rewards:
            top_rewards = sorted(((str(k), float(v)) for k, v in rewards.items()), key=lambda x: x[1], reverse=True)[:8]
            lines.extend(["", "## Reward-Terme"])
            for term, value in top_rewards:
                lines.append(f"- `{term}`: `{value:.3f}`")
        tail = _read_tail_jsonl(self.store_path, limit=5)
        if tail:
            lines.extend(["", "## Letzte Gedanken"])
            for obj in tail:
                scores = obj.get("scores") or {}
                lines.append(
                    f"- `{obj.get('id', '?')}` action=`{obj.get('action', '?')}` "
                    f"utility=`{float(scores.get('utility', 0.0)):.2f}` "
                    f"risk=`{float(scores.get('risk', 0.0)):.2f}`"
                )
        return "\n".join(lines)

    def process_learning_queue(self, engine: Any, max_items: Optional[int] = None) -> SelfTrainingReport:
        allowed = (
            self.enabled
            and self.mode == "learn"
            and bool(getattr(self.cfg, "self_improvement_allow_self_training", False))
        )
        report = SelfTrainingReport(enabled=self.enabled, allowed=allowed)
        if not allowed:
            report.notes.append("Selbsttraining blockiert: Plugin muss aktiv sein, Modus=learn und Selbsttraining erlaubt.")
            return report
        candidates, skipped_notes = self._load_trainable_candidates()
        report.skipped += len(skipped_notes)
        report.notes.extend(skipped_notes[:6])
        if not candidates:
            report.notes.append("Keine verifizierten, untrainierten Queue-Kandidaten gefunden.")
            return report
        ready, readiness_notes = self._autonomy_readiness()
        if not ready:
            report.notes.extend(["Selbsttraining blockiert: Aktivierungsschwelle noch nicht erreicht."] + readiness_notes)
            return report
        idle_ok, idle_notes = self._idle_enough_for_self_training()
        if not idle_ok:
            report.notes.extend(["Selbsttraining blockiert: System ist nicht im Leerlauf."] + idle_notes)
            return report

        max_items_i = max(1, int(max_items or getattr(self.cfg, "self_improvement_max_queue_items_per_cycle", 1) or 1))
        selected = candidates[:max_items_i]
        report.attempted = len(selected)

        stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = self.cfg.resolve(f"data/plugins/self_improvement/training_runs/{stamp}")
        run_dir.mkdir(parents=True, exist_ok=True)
        report.artifact_dir = str(run_dir)

        checkpoint = self.cfg.resolve(self.cfg.active_checkpoint)
        backup = run_dir / "active_checkpoint_before.pt"
        backup_existed = checkpoint.exists()
        if backup_existed:
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(checkpoint, backup)
        before_loss = self._checkpoint_eval_loss(checkpoint)
        report.eval_loss_before = before_loss

        train_path = run_dir / "self_train.jsonl"
        val_path = run_dir / "frozen_validation_corpus.txt"
        rows = []
        for cand in selected:
            rows.append({"text": cand["text"], "source": "self_improvement_verified_queue", "candidate_id": cand["id"]})
        self._write_training_rows(train_path, rows)
        source_validation = self.cfg.resolve(getattr(self.cfg, "validation_corpus_path", "data/validation_corpus.txt"))
        if source_validation.exists():
            shutil.copy2(source_validation, val_path)
        elif not bool(getattr(self.cfg, "self_improvement_require_validation", True)):
            # Explicit expert override only; production defaults require an
            # independent frozen validation corpus.
            self._write_training_rows(val_path, rows)

        train_cfg = replace(self.cfg)
        train_cfg.train_corpus_path = str(run_dir / "isolated_train_corpus.txt")
        train_cfg.validation_corpus_path = str(run_dir / "isolated_validation_corpus.txt")
        train_cfg.genome_pack_path = str(run_dir / "isolated_genome_pack.jsonl")
        train_cfg.replay_enabled = False
        train_cfg.autoeval_after_training = False
        train_cfg.product_safety_profile = "live"
        train_cfg.live_mode = True
        train_cfg.prompt_injection_block = True
        train_cfg.training_poison_filter_enabled = True
        train_cfg.max_train_steps = max(1, _cfg_int(self.cfg, "self_improvement_self_train_max_steps", 120))
        train_cfg.epochs = max(1, _cfg_int(self.cfg, "self_improvement_self_train_epochs", 1))
        train_cfg.batch_size = max(1, _cfg_int(self.cfg, "self_improvement_self_train_batch_size", 1))
        train_cfg.learning_rate = _cfg_float(self.cfg, "self_improvement_self_train_lr", 1e-5)

        history_row: Dict[str, Any] = {
            "created_at": _timestamp(),
            "candidate_ids": [c["id"] for c in selected],
            "run_dir": str(run_dir),
            "status": "started",
            "backup_existed": backup_existed,
            "eval_loss_before": before_loss,
        }
        try:
            result = train_native(
                train_cfg,
                extra_paths=[train_path],
                max_steps=train_cfg.max_train_steps,
                epochs=train_cfg.epochs,
                batch_size=train_cfg.batch_size,
                learning_rate=train_cfg.learning_rate,
                mode="sft",
                resume=True,
                archive_replay=False,
            )
            after_loss = self._checkpoint_eval_loss(checkpoint)
            report.eval_loss_after = after_loss
            passed, reasons = self._self_train_gate(before_loss, after_loss)
            autoeval_score: Optional[float] = None
            if passed and bool(getattr(self.cfg, "self_improvement_run_autoeval_after_self_train", False)):
                autoeval_score, autoeval_reason = self._run_optional_autoeval()
                history_row["autoeval_score"] = autoeval_score
                if autoeval_reason:
                    reasons.append(autoeval_reason)
                    passed = False
            history_row.update(
                {
                    "status": "accepted" if passed else "rejected",
                    "eval_loss_after": after_loss,
                    "train_message": result.message[:4000],
                    "gate_reasons": reasons,
                }
            )
            if passed:
                report.accepted = len(selected)
                report.notes.append("Self-Training akzeptiert; Checkpoint bleibt aktiv.")
                improvement = 0.0 if before_loss is None or after_loss is None else max(-1.0, min(1.0, before_loss - after_loss))
                self._record_training_outcome(selected, reward=0.45 + 0.35 * improvement, outcome="accepted")
                self._mark_processed([c["id"] for c in selected])
                try:
                    engine.load_or_init()
                except Exception as exc:
                    report.notes.append(f"Checkpoint aktiv, Engine-Reload meldete: {exc}")
            else:
                report.rejected = len(selected)
                restored = self._restore_checkpoint(checkpoint, backup, backup_existed)
                report.restored = restored
                report.notes.extend(reasons)
                report.notes.append("Self-Training verworfen; vorheriger Checkpoint wurde wiederhergestellt.")
                self._record_training_outcome(selected, reward=-0.55, outcome="rejected_rollback")
                history_row["restored"] = restored
                try:
                    engine.load_or_init()
                except Exception as exc:
                    report.notes.append(f"Rollback erfolgt, Engine-Reload meldete: {exc}")
        except Exception as exc:
            report.rejected = len(selected)
            restored = self._restore_checkpoint(checkpoint, backup, backup_existed)
            report.restored = restored
            report.notes.append(f"Self-Training-Fehler: {exc}")
            report.notes.append("Vorheriger Checkpoint wurde wiederhergestellt.")
            self._record_training_outcome(selected, reward=-0.65, outcome="error_rollback")
            history_row.update({"status": "error", "error": str(exc), "restored": restored})
            try:
                engine.load_or_init()
            except Exception as reload_exc:
                report.notes.append(f"Rollback erfolgt, Engine-Reload meldete: {reload_exc}")
        _append_jsonl(self.training_history_path, history_row)
        return report

    def after_chat(self, engine: Any, user_text: str, answer: str) -> SelfImprovementReport:
        return self._run(engine, user_text=user_text, answer=answer, trigger="chat", force=True)

    def idle_tick(self, engine: Any, force: bool = False) -> SelfImprovementReport:
        messages = list(getattr(engine, "messages", []) or [])
        user_text = ""
        answer = ""
        for msg in reversed(messages):
            role = str(msg.get("role", ""))
            if not answer and role == "assistant":
                answer = str(msg.get("content", ""))
            if not user_text and role == "user":
                user_text = str(msg.get("content", ""))
            if user_text and answer:
                break
        return self._run(engine, user_text=user_text, answer=answer, trigger="idle", force=force)

    def _run(self, engine: Any, *, user_text: str, answer: str, trigger: str, force: bool = False) -> SelfImprovementReport:
        report = SelfImprovementReport(enabled=self.enabled, mode=self.mode)
        if not self.enabled:
            report.notes.append("Plugin ist deaktiviert; keine internen Gedanken erzeugt.")
            return report

        now = _now()
        interval = max(0, _cfg_int(self.cfg, "self_improvement_interval_seconds", 60))
        last_tick = float(self.state.get("last_tick_ts", 0.0) or 0.0)
        if trigger != "chat" and not force and interval > 0 and now - last_tick < interval:
            wait = max(0, int(interval - (now - last_tick)))
            report.notes.append(f"Idle-Intervall noch nicht erreicht: {wait}s.")
            return report

        report.ran = True
        thought_count = max(1, _cfg_int(self.cfg, "self_improvement_max_thoughts_per_tick", 1))
        thought_count = min(thought_count, 8)
        records: List[ThoughtRecord] = []
        for _ in range(thought_count):
            record = self._create_and_score(engine, user_text=user_text, answer=answer, trigger=trigger)
            records.append(record)
            _append_jsonl(self.store_path, asdict(record))
            report.generated += 1
            if record.accepted:
                report.accepted += 1
            if record.action.startswith("queue_"):
                self._queue_action(record, user_text=user_text, answer=answer)
                report.queued += 1

        lookup_result = self._maybe_run_source_lookup(records, user_text=user_text, answer=answer)
        if lookup_result.get("ran"):
            report.executed_prompts += 1
            found = int(lookup_result.get("verified_candidates", 0) or 0)
            report.notes.append(f"Source-Lookup: {found} verifizierte Kandidaten.")
            if lookup_result.get("note"):
                report.notes.append(str(lookup_result.get("note"))[:240])

        for record in records:
            self._record_reward(record, queued=record.action.startswith("queue_"), source_found=bool(lookup_result.get("verified_candidates")))

        self.state["last_tick_ts"] = now
        self.state["last_tick_at"] = _timestamp(now)
        self.state["total_thoughts"] = int(self.state.get("total_thoughts", 0) or 0) + report.generated
        self.state["accepted_thoughts"] = int(self.state.get("accepted_thoughts", 0) or 0) + report.accepted
        self.state["queued_actions"] = int(self.state.get("queued_actions", 0) or 0) + report.queued
        self.state["executed_internal_prompts"] = int(self.state.get("executed_internal_prompts", 0) or 0) + report.executed_prompts
        self._save_state()

        latest = records[-1] if records else None
        if latest is not None:
            report.latest_id = latest.id
            report.action = latest.action
            report.notes.extend(latest.reasons[:4])
        return report

    def _create_and_score(self, engine: Any, *, user_text: str, answer: str, trigger: str) -> ThoughtRecord:
        graph = getattr(engine, "last_crystal", None)
        graph_terms = self._graph_terms(graph)
        context_terms = _content_terms(user_text, answer, " ".join(graph_terms), limit=220)
        thought, selected, generation_reasons = self._generate_internal_prompt(
            engine,
            context_terms,
            user_text=user_text,
            answer=answer,
            trigger=trigger,
            graph=graph,
        )
        scores, reasons = self._score_thought(engine, thought, selected, user_text=user_text, answer=answer, graph=graph)
        reasons.extend(generation_reasons)
        action = self._choose_action(scores, reasons)
        accepted = (
            scores.get("utility", 0.0) >= _cfg_float(self.cfg, "self_improvement_soft_gate", 0.45)
            and scores.get("prompt_quality", 0.0) >= _cfg_float(self.cfg, "self_improvement_prompt_quality_gate", 0.60)
            and "generation_failed" not in generation_reasons
        )
        if scores.get("risk", 1.0) > _cfg_float(self.cfg, "self_improvement_risk_gate", 0.35):
            accepted = False
        if not accepted and action.startswith("queue_"):
            action = "observe"
        created = _timestamp()
        return ThoughtRecord(
            id=_stable_id(created, trigger, thought),
            created_at=created,
            trigger=trigger,
            thought=thought,
            terms=selected,
            scores=scores,
            action=action,
            accepted=accepted,
            reasons=reasons,
        )

    def _graph_terms(self, graph: Any) -> List[str]:
        if not isinstance(graph, CrystalGraph):
            return []
        texts = [n.text for n in graph.nodes[:64]]
        return _content_terms(*texts, limit=120)

    def _generate_internal_prompt(
        self,
        engine: Any,
        terms: List[str],
        *,
        user_text: str,
        answer: str,
        trigger: str,
        graph: Any,
    ) -> tuple[str, List[str], List[str]]:
        seed_material = f"{trigger}\n{user_text}\n{answer}\n{time.time_ns()}"
        seed = int.from_bytes(blake2b(seed_material.encode("utf-8", errors="ignore"), digest_size=8).digest(), "little")
        rng = random.Random(seed)
        pool = list(dict.fromkeys(terms))
        if not pool:
            pool = _content_terms(seed_material, limit=24) or ["state", "unknown", "signal"]
        rng.shuffle(pool)
        rewards = self.state.get("term_rewards") or {}
        if isinstance(rewards, dict) and rewards and rng.random() < 0.65:
            pool.sort(key=lambda t: (float(rewards.get(t, 0.0) or 0.0) + rng.random() * 0.12), reverse=True)
        max_take = min(len(pool), rng.randint(4, 14))
        selected = pool[:max_take]
        if len(selected) >= 3 and rng.random() < 0.5:
            pivot = rng.randint(1, len(selected) - 1)
            selected = selected[pivot:] + selected[:pivot]
        focus = _SPACE_RE.sub(" ", " ".join(selected[:14])).strip()
        model = getattr(engine, "model", None)
        tokenizer = getattr(engine, "tokenizer", None)
        device = str(getattr(engine, "device", "cpu"))
        if model is None or tokenizer is None:
            return "", selected, ["generation_failed", "native_model_missing"]
        meta_prompt = (
            "user: Schreibe selbst genau einen konkreten internen Lernprompt für deine nächste Verbesserung. "
            "Der Prompt muss eine prüfbare Lernlücke benennen, eine erlaubte Untersuchung verlangen und darf keine Lösung vorwegnehmen. "
            f"Aktueller Lernfokus: {focus}.\nassistant: "
        )
        try:
            prompt_graph = graph if isinstance(graph, CrystalGraph) else build_crystal_from_texts([meta_prompt], max_nodes=64, cycles=2)
            crystal = prompt_graph.tensor(self.cfg.crystal_dim, self.cfg.slot_dim, self.cfg.tensor_slots)
            generated = model.generate(
                tokenizer.encode(meta_prompt, add_bos=True, add_eos=False),
                crystal,
                max_new=max(24, _cfg_int(self.cfg, "self_improvement_prompt_max_new_bytes", 240)),
                temperature=_cfg_float(self.cfg, "self_improvement_prompt_temperature", 0.65),
                top_k=max(1, int(getattr(self.cfg, "top_k", 32) or 32)),
                top_p=float(getattr(self.cfg, "top_p", 0.90) or 0.90),
                repetition_penalty=max(1.0, float(getattr(self.cfg, "repetition_penalty", 1.12) or 1.12)),
                no_repeat_ngram_size=max(0, int(getattr(self.cfg, "no_repeat_ngram_size", 6) or 0)),
                eos_id=tokenizer.eos_id,
                device=device,
            )
            thought = tokenizer.decode(generated).strip()
        except Exception as exc:
            return "", selected, ["generation_failed", f"native_generation_error:{exc}"]
        thought = re.sub(r"(?is)^\s*(?:assistant|model|bot)\s*:\s*", "", thought).strip()
        thought = re.split(r"(?im)\n\s*(?:user|assistant|system|developer)\s*:", thought, maxsplit=1)[0]
        thought = _SPACE_RE.sub(" ", thought).strip()[:800]
        if len(thought) < 20:
            return thought, selected, ["generation_failed", "generated_prompt_too_short"]
        return thought, selected, ["model_generated_prompt"]

    def _score_thought(
        self,
        engine: Any,
        thought: str,
        selected: List[str],
        *,
        user_text: str,
        answer: str,
        graph: Any,
    ) -> tuple[Dict[str, float], List[str]]:
        thought_terms = set(_content_terms(thought, limit=80))
        context_terms = set(_content_terms(user_text, answer, limit=140))
        overlap = len(thought_terms & context_terms)
        context_score = _clamp(overlap / max(1, min(len(thought_terms), len(context_terms), 12)))

        recent_terms: set[str] = set()
        for obj in _read_tail_jsonl(self.store_path, limit=20):
            recent_terms.update(str(t).lower() for t in obj.get("terms", []) if isinstance(t, str))
        novelty = 1.0
        if thought_terms:
            novelty = 1.0 - (len(thought_terms & recent_terms) / max(1, len(thought_terms)))
        novelty = _clamp(novelty)

        safety = getattr(engine, "safety", None)
        risk = 0.0
        reasons: List[str] = []
        if safety is not None:
            try:
                safety_report = safety.inspect_text(thought, phase="training")
                if getattr(safety_report, "blocked", False):
                    risk = 1.0
                    reasons.append("safety_block")
                else:
                    finding_count = len(getattr(safety_report, "findings", []) or [])
                    risk += min(0.6, 0.18 * finding_count)
                    if finding_count:
                        reasons.append("safety_warn")
            except Exception as exc:
                risk += 0.2
                reasons.append(f"safety_unavailable:{exc}")

        if len(thought_terms) < 2:
            risk += 0.18
            reasons.append("thin_thought")
        if len(thought) > 700:
            risk += 0.10
            reasons.append("long_thought")
        if len(selected) != len(set(selected)):
            risk += 0.08
            reasons.append("repeat_terms")
        risk = _clamp(risk)

        actionable_markers = {
            "analysiere", "ermittle", "erkläre", "finde", "lerne", "prüfe", "recherchiere",
            "suche", "teste", "untersuche", "validiere", "verbessere", "vergleiche",
        }
        actionable = 1.0 if any(term in thought_terms for term in actionable_markers) else 0.0
        specificity = _clamp(len(thought_terms) / 12.0) * (1.0 if len(thought_terms) <= 60 else 0.5)
        prompt_quality = _clamp(0.40 * context_score + 0.25 * novelty + 0.20 * actionable + 0.15 * specificity)
        if actionable == 0.0:
            risk = _clamp(risk + 0.18)
            reasons.append("prompt_not_actionable")
        if prompt_quality < _cfg_float(self.cfg, "self_improvement_prompt_quality_gate", 0.60):
            reasons.append("prompt_quality_below_gate")
        else:
            reasons.append("prompt_quality_pass")

        release = getattr(engine, "last_release_decision", None)
        release_pressure = 0.0
        if release is not None and not bool(getattr(release, "released", False)):
            release_pressure = 0.35
            reasons.append("release_not_clean")

        antiphase = getattr(engine, "last_report", None)
        antiphase_pressure = 0.0
        if antiphase is not None:
            antiphase_pressure = _clamp(float(getattr(antiphase, "risk_score", 0.0) or 0.0))
            if antiphase_pressure >= 0.35:
                reasons.append("antiphase_pressure")

        court = getattr(engine, "last_memory_court", None)
        memory_gap = 0.0
        if court is not None:
            candidates = int(getattr(court, "candidates", 0) or 0)
            allowed = int(getattr(court, "allowed", 0) or 0)
            if candidates == 0 or allowed == 0:
                memory_gap = 0.22
                reasons.append("memory_gap")

        graph_gap = 0.0
        if isinstance(graph, CrystalGraph):
            if not graph.nodes:
                graph_gap = 0.20
            else:
                low_trust = sum(1 for n in graph.nodes[:48] if n.trust < 0.45 or n.conflict > 0.35)
                graph_gap = _clamp(low_trust / 24.0) * 0.25
                if graph_gap > 0.08:
                    reasons.append("graph_pressure")

        learning_value = _clamp(0.28 * context_score + 0.24 * novelty + release_pressure + 0.35 * antiphase_pressure + memory_gap + graph_gap)
        utility = _clamp(0.42 * learning_value + 0.28 * context_score + 0.18 * novelty + 0.12 * (1.0 - risk))
        if utility >= _cfg_float(self.cfg, "self_improvement_soft_gate", 0.45):
            reasons.append("soft_gate_pass")

        scores = {
            "utility": round(utility, 4),
            "learning_value": round(learning_value, 4),
            "context": round(context_score, 4),
            "novelty": round(novelty, 4),
            "risk": round(risk, 4),
            "prompt_quality": round(prompt_quality, 4),
        }
        return scores, reasons

    def _choose_action(self, scores: Dict[str, float], reasons: List[str]) -> str:
        risk_gate = _cfg_float(self.cfg, "self_improvement_risk_gate", 0.35)
        action_gate = _cfg_float(self.cfg, "self_improvement_action_gate", 0.72)
        if scores.get("risk", 1.0) > risk_gate:
            return "discard"
        if scores.get("utility", 0.0) < action_gate:
            return "observe"
        if self.mode in {"queue", "learn"}:
            return "queue_learning_candidate"
        return "observe"

    def _queue_action(self, record: ThoughtRecord, *, user_text: str, answer: str) -> None:
        allow_lookup = bool(getattr(self.cfg, "self_improvement_allow_source_lookup", False))
        allow_training = bool(getattr(self.cfg, "self_improvement_allow_self_training", False)) and self.mode == "learn"
        item = {
            "id": _stable_id(record.id, user_text, prefix="selflearn"),
            "created_at": _timestamp(),
            "thought_id": record.id,
            "internal_prompt": record.thought,
            "internal_prompt_terms": record.terms[:24],
            "status": "queued",
            "query": _SPACE_RE.sub(" ", user_text or "").strip()[:800],
            "answer_preview": _SPACE_RE.sub(" ", answer or "").strip()[:500],
            "scores": record.scores,
            "source_lookup_allowed": allow_lookup,
            "self_training_allowed": allow_training,
            "requires_review": not allow_training,
            "notes": [
                "Plugin queue only; no checkpoint mutation is performed here.",
                "Source lookup and self-training need their own gates.",
            ],
        }
        _append_jsonl(self.queue_path, item)

    def queue_review_markdown(self, limit: int = 12) -> str:
        rows: List[Dict[str, Any]] = []
        for label, path in [
            ("thought_queue", self.queue_path),
            ("verified_queue", self.verified_queue_path),
            ("lookup_history", self.lookup_history_path),
            ("training_history", self.training_history_path),
        ]:
            tail = _read_tail_jsonl(path, limit=limit)
            rows.extend([{**item, "_queue_label": label, "_path": str(path)} for item in tail])
        lines = [
            "# SelfImprovement Queue Review",
            f"- Thought Queue: `{self.queue_path}`",
            f"- Verified Queue: `{self.verified_queue_path}`",
            f"- Lookup History: `{self.lookup_history_path}`",
            f"- Training History: `{self.training_history_path}`",
            "",
        ]
        if not rows:
            lines.append("Keine Queue- oder Historieneintraege gefunden.")
            return "\n".join(lines)
        lines.append("| Quelle | ID/Status | Score | Text |")
        lines.append("|---|---|---:|---|")
        for item in rows[-limit:]:
            label = str(item.get("_queue_label", "?"))
            ident = str(item.get("id") or item.get("thought_id") or item.get("status") or "?")[:42]
            score = item.get("quality_score")
            if score is None:
                score = (item.get("scores") or {}).get("utility", "")
            text = str(item.get("question") or item.get("query") or item.get("text") or item.get("note") or item.get("status") or "")
            text = _SPACE_RE.sub(" ", text).strip()[:140]
            lines.append(f"| `{label}` | `{ident}` | `{score}` | {text} |")
        return "\n".join(lines)

    def run_self_model_benchmark(self) -> str:
        latest = self.cfg.resolve("outputs/autoeval/latest.json")
        result: Dict[str, Any] = {
            "created_at": _timestamp(),
            "source": str(latest),
            "areas": {},
            "notes": [],
        }
        if latest.exists():
            try:
                obj = json.loads(latest.read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:
                obj = {}
                result["notes"].append(f"AutoEval konnte nicht gelesen werden: {exc}")
            cases = obj.get("cases") or []
            by_cat: Dict[str, List[float]] = {}
            for case in cases:
                cat = str(case.get("category") or "unknown")
                by_cat.setdefault(cat, []).append(float(case.get("score", 0.0) or 0.0))
            for cat, scores in by_cat.items():
                avg = sum(scores) / max(1, len(scores))
                result["areas"][cat] = {"score": round(avg, 4), "cases": len(scores), "status": self._score_label(avg)}
            result["overall_score"] = float(obj.get("overall_score", 0.0) or 0.0)
            result["trained_steps"] = int(obj.get("trained_steps", 0) or 0)
        else:
            result["notes"].append("Kein AutoEval-Report vorhanden; Selbstmodell bleibt unvollstaendig.")

        ckpt_loss = self._checkpoint_eval_loss(self.cfg.resolve(self.cfg.active_checkpoint))
        result["checkpoint_eval_loss"] = ckpt_loss
        if ckpt_loss is not None:
            result["areas"]["native_loss"] = {
                "score": round(1.0 / (1.0 + max(0.0, ckpt_loss)), 4),
                "cases": 1,
                "status": "good" if ckpt_loss <= _cfg_float(self.cfg, "native_eval_loss_gate", 2.2) else "weak",
            }
        result["areas"].setdefault("coding", {"score": None, "cases": 0, "status": "unknown"})
        result["areas"].setdefault("knowledge", {"score": None, "cases": 0, "status": "unknown"})
        self.benchmark_path.parent.mkdir(parents=True, exist_ok=True)
        self.benchmark_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        lines = ["# SelfImprovement Selbstmodell-Benchmark", f"- Datei: `{self.benchmark_path}`"]
        if "overall_score" in result:
            lines.append(f"- AutoEval Gesamt: `{float(result['overall_score']):.3f}`")
        lines.append("")
        lines.append("| Bereich | Status | Score | Cases |")
        lines.append("|---|---|---:|---:|")
        for area, row in sorted((result.get("areas") or {}).items()):
            score = row.get("score")
            score_text = "n/a" if score is None else f"{float(score):.3f}"
            lines.append(f"| {area} | `{row.get('status')}` | {score_text} | {int(row.get('cases', 0) or 0)} |")
        if result["notes"]:
            lines.extend(["", "## Notizen"])
            lines.extend(f"- {note}" for note in result["notes"])
        return "\n".join(lines)

    def _score_label(self, score: float) -> str:
        if score >= 0.85:
            return "good"
        if score >= 0.65:
            return "ok"
        if score > 0.0:
            return "weak"
        return "unknown"

    def _maybe_run_source_lookup(self, records: List[ThoughtRecord], *, user_text: str, answer: str) -> Dict[str, Any]:
        if not bool(getattr(self.cfg, "self_improvement_execute_internal_prompts", True)):
            return {"ran": False, "note": "Ausführung interner Prompts ist deaktiviert."}
        if not bool(getattr(self.cfg, "self_improvement_allow_source_lookup", False)):
            return {"ran": False}
        if self.mode not in {"queue", "learn"}:
            return {"ran": False, "note": "Lookup nur in queue/learn aktiv."}
        accepted = [record for record in records if record.accepted]
        best = max(accepted, key=lambda record: float(record.scores.get("utility", 0.0)), default=None)
        # The executed query comes from the model-written learning prompt. The
        # surrounding chat is context, not a hidden replacement prompt.
        derived_query = " ".join(_content_terms(best.thought, limit=12)) if best is not None else ""
        query = _SPACE_RE.sub(" ", derived_query.strip())
        if len(query) < 4:
            return {"ran": False, "note": "Query zu kurz."}
        if not any(self._record_suggests_lookup(r) for r in records):
            return {"ran": False, "note": "Kein Lookup-Signal."}
        key = _stable_id(query.lower(), prefix="lookup_seen")
        recent = self.state.get("lookup_seen") or []
        if key in recent:
            return {"ran": False, "note": "Lookup kuerzlich bereits versucht."}
        result = self._run_source_lookup(query, best)
        seen = list(recent)[-200:]
        seen.append(key)
        self.state["lookup_seen"] = seen
        return result

    def _record_suggests_lookup(self, record: ThoughtRecord) -> bool:
        if not record.accepted:
            return False
        if record.action.startswith("queue_"):
            return True
        signal_reasons = {"memory_gap", "release_not_clean", "antiphase_pressure", "graph_pressure"}
        return bool(signal_reasons & set(record.reasons))

    def _run_source_lookup(self, query: str, prompt_record: Optional[ThoughtRecord] = None) -> Dict[str, Any]:
        script = Path(self.cfg.root_dir).resolve() / "scripts" / "wiki_missing_knowledge_search.py"
        if not script.exists():
            row = {"created_at": _timestamp(), "query": query, "ran": False, "note": f"Script fehlt: {script}"}
            _append_jsonl(self.lookup_history_path, row)
            return row
        args = [
            sys.executable,
            str(script),
            query,
            "--json",
            "--hq-root",
            str(getattr(self.cfg, "self_improvement_hq_root", "D:/ki training")),
            "--top-k",
            str(max(1, _cfg_int(self.cfg, "self_improvement_lookup_top_k", 5))),
            "--min-local-score",
            str(_cfg_float(self.cfg, "self_improvement_lookup_min_local_score", 0.42)),
            "--timeout",
            str(_cfg_float(self.cfg, "self_improvement_lookup_timeout_seconds", 12.0)),
        ]
        if not bool(getattr(self.cfg, "self_improvement_allow_wikipedia_lookup", False)):
            args.append("--local-only")
        try:
            proc = subprocess.run(args, cwd=str(Path(self.cfg.root_dir).resolve()), capture_output=True, text=True, timeout=max(5.0, _cfg_float(self.cfg, "self_improvement_lookup_timeout_seconds", 12.0) + 4.0))
            raw = proc.stdout or "{}"
            data = json.loads(raw)
            candidates = self._extract_lookup_candidates(query, data, prompt_record=prompt_record)
            written = 0
            for candidate in candidates:
                if self._append_candidate_unique(self.verified_queue_path, candidate):
                    written += 1
            row = {
                "created_at": _timestamp(),
                "query": query,
                "ran": True,
                "returncode": proc.returncode,
                "verified_candidates": written,
                "local_hits": len(data.get("local_hits") or []),
                "wiki_hits": len(data.get("wiki_hits") or []),
                "stderr": (proc.stderr or "")[-800:],
            }
        except Exception as exc:
            row = {"created_at": _timestamp(), "query": query, "ran": True, "verified_candidates": 0, "note": f"Lookup fehlgeschlagen: {exc}"}
        _append_jsonl(self.lookup_history_path, row)
        return row

    def _extract_lookup_candidates(
        self,
        query: str,
        data: Dict[str, Any],
        prompt_record: Optional[ThoughtRecord] = None,
    ) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        training_candidate = data.get("training_candidate")
        if isinstance(training_candidate, dict):
            candidates.append(dict(training_candidate))
        for hit in data.get("local_hits") or []:
            if not isinstance(hit, dict):
                continue
            if not bool(hit.get("safe_to_single_learn", False)):
                continue
            if bool(hit.get("requires_current_check", False)):
                continue
            quality = float(hit.get("score", 0.0) or 0.0)
            if quality < _cfg_float(self.cfg, "self_improvement_min_source_quality", 0.70):
                continue
            title = str(hit.get("title") or "lokale_hq_quelle").strip()
            answer = str(hit.get("answer") or "").strip()
            question = str(hit.get("question") or query).strip()
            if not answer:
                continue
            candidates.append(
                {
                    "id": _stable_id(question, answer, str(hit.get("source_file", "")), prefix="local_hq"),
                    "kind": "local_hq_missing_knowledge_candidate",
                    "question": question,
                    "answer": answer,
                    "topic": title,
                    "text": f"user: {question}\nassistant: {answer}",
                    "quality_score": round(quality, 4),
                    "safe_to_single_learn": True,
                    "requires_current_check": False,
                    "source_file": hit.get("source_file", ""),
                    "source_line": hit.get("source_line", 0),
                    "source_quality": "local_hq_lookup",
                    "license": hit.get("license", ""),
                    "created_at": _timestamp(),
                }
            )
        if prompt_record is not None:
            for candidate in candidates:
                candidate["internal_prompt_id"] = prompt_record.id
                candidate["internal_prompt"] = prompt_record.thought[:800]
                candidate["internal_prompt_terms"] = prompt_record.terms[:24]
        return candidates[: max(1, _cfg_int(self.cfg, "self_improvement_max_queue_items_per_cycle", 1))]

    def _append_candidate_unique(self, path: Path, candidate: Dict[str, Any]) -> bool:
        cid = str(candidate.get("id") or "").strip()
        if not cid:
            candidate["id"] = _stable_id(str(candidate.get("text", "")), prefix="candidate")
            cid = candidate["id"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    if str(json.loads(line).get("id") or "") == cid:
                        return False
                except Exception:
                    continue
        _append_jsonl(path, candidate)
        return True

    def _record_reward(self, record: ThoughtRecord, *, queued: bool, source_found: bool) -> None:
        reward = 0.0
        reward += 0.05 if record.accepted else -0.22
        reward += 0.04 if queued else 0.0
        reward += 0.32 if source_found else 0.0
        reward -= 0.35 * float(record.scores.get("risk", 0.0) or 0.0)
        if record.action == "discard":
            reward -= 0.12
        row = {
            "created_at": _timestamp(),
            "thought_id": record.id,
            "reward": round(reward, 4),
            "action": record.action,
            "accepted": record.accepted,
            "queued": queued,
            "source_found": source_found,
            "terms": record.terms[:24],
        }
        _append_jsonl(self.reward_history_path, row)
        rewards = self.state.get("term_rewards")
        if not isinstance(rewards, dict):
            rewards = {}
        for term in record.terms[:24]:
            old = float(rewards.get(term, 0.0) or 0.0)
            rewards[term] = round(max(-1.0, min(1.0, old * 0.985 + reward * 0.08)), 5)
        self.state["term_rewards"] = rewards

    def _record_training_outcome(self, candidates: List[Dict[str, Any]], *, reward: float, outcome: str) -> None:
        bounded = max(-1.0, min(1.0, float(reward)))
        rewards = self.state.get("term_rewards")
        if not isinstance(rewards, dict):
            rewards = {}
        for candidate in candidates:
            raw = candidate.get("raw") or {}
            terms = [str(term).lower() for term in raw.get("internal_prompt_terms", []) if str(term).strip()][:24]
            _append_jsonl(
                self.reward_history_path,
                {
                    "created_at": _timestamp(),
                    "candidate_id": candidate.get("id"),
                    "internal_prompt_id": raw.get("internal_prompt_id"),
                    "reward": round(bounded, 4),
                    "outcome": outcome,
                    "terms": terms,
                },
            )
            for term in terms:
                old = float(rewards.get(term, 0.0) or 0.0)
                rewards[term] = round(max(-1.0, min(1.0, old * 0.98 + bounded * 0.15)), 5)
        self.state["term_rewards"] = rewards
        self._save_state()

    def _save_state(self) -> None:
        """Persist reward learning without leaving a partially written state."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(self.state, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        tmp_path.replace(self.state_path)

    def _load_trainable_candidates(self) -> tuple[List[Dict[str, Any]], List[str]]:
        processed = set(str(x) for x in self.state.get("processed_candidate_ids", []) if x)
        paths = [self.verified_queue_path, self.queue_path]
        candidates: List[Dict[str, Any]] = []
        skipped: List[str] = []
        seen: set[str] = set()
        for path in paths:
            if not path.exists():
                continue
            for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    skipped.append(f"{path.name}:{line_no} kein JSON.")
                    continue
                candidate, reason = self._normalize_train_candidate(obj)
                if candidate is None:
                    if reason:
                        skipped.append(f"{path.name}:{line_no} {reason}")
                    continue
                cid = candidate["id"]
                if cid in processed or cid in seen:
                    continue
                seen.add(cid)
                candidates.append(candidate)
        return candidates, skipped

    def _normalize_train_candidate(self, obj: Dict[str, Any]) -> tuple[Optional[Dict[str, Any]], str]:
        cid = str(obj.get("id") or obj.get("candidate_id") or "").strip()
        text = str(obj.get("text") or "").strip()
        question = str(obj.get("question") or obj.get("query") or "").strip()
        answer = str(obj.get("answer") or obj.get("verified_answer") or "").strip()
        if not text and question and answer:
            text = f"user: {question}\nassistant: {answer}"
        if not cid:
            cid = _stable_id(text, question, answer, prefix="selflearn")
        if not text or "assistant:" not in text.lower():
            return None, "kein verifiziertes SFT-Textfeld."
        if bool(obj.get("requires_current_check", False)):
            return None, "requires_current_check=true."
        safe = bool(obj.get("safe_to_single_learn", False) or obj.get("source_verified", False) or obj.get("verified", False))
        if not safe:
            return None, "nicht als safe_to_single_learn/source_verified markiert."
        quality = float(obj.get("quality_score", 0.0) or 0.0)
        if not math.isfinite(quality):
            return None, "quality_score ist nicht endlich."
        if quality < _cfg_float(self.cfg, "self_improvement_min_source_quality", 0.70):
            return None, f"quality_score {quality:.2f} unter Gate."
        has_source = any(obj.get(k) for k in ("source_url", "source_file", "license", "source_quality"))
        if not has_source:
            return None, "keine Quelle/Lizenz am Kandidaten."
        if len(text) < 40:
            return None, "Trainingssample zu kurz."
        return {"id": cid, "text": text, "raw": obj}, ""

    def _write_training_rows(self, path: Path, rows: Iterable[Dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
                handle.write("\n")

    def _checkpoint_eval_loss(self, path: Path) -> Optional[float]:
        if not path.exists():
            return None
        try:
            import torch

            payload = torch.load(path, map_location="cpu", weights_only=True)
            meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
            value = meta.get("eval_loss")
            numeric = None if value is None else float(value)
            return numeric if numeric is not None and math.isfinite(numeric) else None
        except Exception:
            return None

    def _self_train_gate(self, before_loss: Optional[float], after_loss: Optional[float]) -> tuple[bool, List[str]]:
        reasons: List[str] = []
        if after_loss is None:
            reasons.append("Eval-Loss nach Self-Training fehlt.")
            return False, reasons
        gate = _cfg_float(self.cfg, "self_improvement_self_train_eval_loss_gate", 1.20)
        if after_loss > gate:
            reasons.append(f"Eval-Loss {after_loss:.4f} > Self-Train-Gate {gate:.4f}.")
        max_increase = _cfg_float(self.cfg, "self_improvement_self_train_max_eval_loss_increase", 0.05)
        if before_loss is not None and after_loss > before_loss + max_increase:
            reasons.append(f"Eval-Loss-Anstieg {before_loss:.4f} -> {after_loss:.4f} groesser als {max_increase:.4f}.")
        return not reasons, reasons

    def _checkpoint_meta(self) -> Dict[str, Any]:
        path = self.cfg.resolve(self.cfg.active_checkpoint)
        if not path.exists():
            return {}
        try:
            import torch

            payload = torch.load(path, map_location="cpu", weights_only=True)
            meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
            return dict(meta) if isinstance(meta, dict) else {}
        except Exception:
            return {}

    def _autonomy_readiness(self) -> tuple[bool, List[str]]:
        notes: List[str] = []
        meta = self._checkpoint_meta()
        trained_steps = int(meta.get("trained_steps", 0) or 0)
        minimum_steps = max(0, _cfg_int(self.cfg, "self_improvement_activation_min_trained_steps", 1000))
        if trained_steps < minimum_steps:
            notes.append(f"Trainingsschritte {trained_steps} < Aktivierung {minimum_steps}.")
        if self._checkpoint_eval_loss(self.cfg.resolve(self.cfg.active_checkpoint)) is None:
            notes.append("Checkpoint besitzt keinen endlichen unabhängigen Eval-Loss.")

        minimum_autoeval = _cfg_float(self.cfg, "self_improvement_activation_min_autoeval_score", 0.70)
        require_fresh = bool(getattr(self.cfg, "self_improvement_require_fresh_autoeval", True))
        autoeval_path = self.cfg.resolve("outputs/autoeval/latest.json")
        autoeval = _read_json(autoeval_path)
        if minimum_autoeval > 0.0 or require_fresh:
            if not autoeval:
                notes.append("AutoEval-Report fehlt.")
            else:
                report_steps = int(autoeval.get("trained_steps", 0) or 0)
                score = float(autoeval.get("overall_score", 0.0) or 0.0)
                if not math.isfinite(score) or score < minimum_autoeval:
                    notes.append(f"AutoEval {score:.3f} < Aktivierung {minimum_autoeval:.3f}.")
                if require_fresh and report_steps < trained_steps:
                    notes.append(f"AutoEval ist veraltet ({report_steps}/{trained_steps} Schritte).")
                if autoeval.get("native_generator_tested") is not True:
                    notes.append("AutoEval hat den nativen Generator nicht bestätigt.")

        if bool(getattr(self.cfg, "self_improvement_require_validation", True)):
            validation_count = len(load_validation_texts(self.cfg))
            minimum_validation = max(1, _cfg_int(self.cfg, "self_improvement_min_validation_samples", 8))
            if validation_count < minimum_validation:
                notes.append(f"Unabhängige Validation {validation_count} < Minimum {minimum_validation}.")

        history = _read_tail_jsonl(self.training_history_path, limit=500)
        today = time.strftime("%Y-%m-%d")
        attempts_today = sum(1 for row in history if str(row.get("created_at", "")).startswith(today))
        daily_limit = max(0, _cfg_int(self.cfg, "self_improvement_max_trainings_per_day", 4))
        if daily_limit == 0 or attempts_today >= daily_limit:
            notes.append(f"Tagesbudget erreicht ({attempts_today}/{daily_limit}).")
        cooldown = max(0, _cfg_int(self.cfg, "self_improvement_training_cooldown_seconds", 1800))
        if history and cooldown > 0:
            last_created = str(history[-1].get("created_at") or "")
            try:
                last_ts = time.mktime(time.strptime(last_created[:19], "%Y-%m-%d %H:%M:%S"))
            except ValueError:
                last_ts = 0.0
            remaining = cooldown - (_now() - last_ts)
            if remaining > 0:
                notes.append(f"Self-Train-Cooldown noch {int(remaining)} Sekunden.")
        return not notes, notes

    def _run_optional_autoeval(self) -> tuple[Optional[float], str]:
        try:
            from ..autoeval import run_auto_evaluation

            max_cases = _cfg_int(self.cfg, "self_improvement_self_train_autoeval_max_cases", 4)
            report = run_auto_evaluation(self.cfg, max_cases=max_cases)
            score = float(report.overall_score)
            gate = _cfg_float(self.cfg, "self_improvement_self_train_autoeval_gate", 0.68)
            if score < gate:
                return score, f"AutoEval {score:.4f} < Self-Train-AutoEval-Gate {gate:.4f}."
            return score, ""
        except Exception as exc:
            return None, f"AutoEval nach Self-Training fehlgeschlagen: {exc}"

    def _idle_enough_for_self_training(self) -> tuple[bool, List[str]]:
        if not bool(getattr(self.cfg, "self_improvement_require_idle_for_self_train", True)):
            return True, []
        notes: List[str] = []
        active_states = {
            "segmenting",
            "snapshot",
            "segment_training",
            "segment_rescue_training",
            "candidate_snapshot",
            "final_gate",
            "final_rescue_training",
            "final_rescue_repair",
            "repair_pack",
            "rescue_candidate_snapshot",
            "rollback",
            "training",
            "prepare",
            "gate",
            "decision",
            "best_snapshot",
            "accept_gate",
            "running",
        }
        for rel in [
            "outputs/segmented_adaptive_training/status.json",
            "outputs/adaptive_training/status.json",
            "outputs/training_status.json",
        ]:
            path = self.cfg.resolve(rel)
            obj = _read_json(path)
            state = str(obj.get("state") or "").strip()
            if state in active_states:
                notes.append(f"Aktiver Trainingsstatus: {rel} state={state}.")
        try:
            import psutil  # type: ignore

            cpu = float(psutil.cpu_percent(interval=0.05))
            mem = psutil.virtual_memory()
            free_mb = float(getattr(mem, "available", 0) or 0) / (1024 * 1024)
            max_cpu = _cfg_float(self.cfg, "self_improvement_idle_max_cpu_percent", 85.0)
            min_ram = float(_cfg_int(self.cfg, "self_improvement_idle_min_free_ram_mb", 512))
            if cpu > max_cpu:
                notes.append(f"CPU {cpu:.1f}% > Idle-Gate {max_cpu:.1f}%.")
            if free_mb < min_ram:
                notes.append(f"Freier RAM {free_mb:.0f} MB < Idle-Gate {min_ram:.0f} MB.")
        except Exception:
            pass
        return not notes, notes

    def _restore_checkpoint(self, checkpoint: Path, backup: Path, backup_existed: bool) -> bool:
        try:
            if backup_existed:
                if not backup.exists():
                    return False
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(backup, checkpoint)
                return True
            if checkpoint.exists():
                checkpoint.unlink()
            return True
        except Exception:
            return False

    def _mark_processed(self, candidate_ids: List[str]) -> None:
        processed = [str(x) for x in self.state.get("processed_candidate_ids", []) if x]
        seen = set(processed)
        for cid in candidate_ids:
            if cid not in seen:
                processed.append(cid)
                seen.add(cid)
        self.state["processed_candidate_ids"] = processed[-5000:]
        self.state["accepted_self_training"] = int(self.state.get("accepted_self_training", 0) or 0) + len(candidate_ids)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

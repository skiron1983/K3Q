from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional
import asyncio
import hashlib
import json
import re
import shutil
import time

from .atomic_io import atomic_write_bytes, atomic_write_path_async
from .config import K3QNativeConfig
from .log import logger


@dataclass
class CheckpointSnapshot:
    path: str
    source: str
    label: str
    created_at: str
    existed: bool
    size: int = 0
    sha256: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FileSnapshot:
    relative_path: str
    archive_path: str
    existed: bool
    size: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingStateSnapshot:
    path: str
    label: str
    created_at: str
    files: list[FileSnapshot]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "label": self.label,
            "created_at": self.created_at,
            "files": [f.as_dict() for f in self.files],
        }


@dataclass
class GateDecision:
    passed: bool
    reasons: list[str]
    metrics: Dict[str, Any]
    restored_from: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _safe_label(label: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_.-]+", "_", (label or "checkpoint").strip())
    return value.strip("._")[:80] or "checkpoint"


def _file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest for checkpoint integrity checks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file_atomic(src: Path, dst: Path) -> None:
    """Copy a file through the shared atomic writer."""
    atomic_write_bytes(dst, src.read_bytes())


async def _copy_file_atomic_async(src: Path, dst: Path) -> None:
    """Copy a file without blocking the active asyncio event loop."""
    data = await asyncio.to_thread(src.read_bytes)
    await atomic_write_path_async(dst, data)


def _log_background_checkpoint_result(task: asyncio.Task[None]) -> None:
    try:
        task.result()
    except Exception:
        logger.critical("archive_active_checkpoint: async checkpoint archive failed", exc_info=True)


def checkpoint_archive_dir(cfg: K3QNativeConfig) -> Path:
    path = cfg.resolve("checkpoints/archive")
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoint_manifest_path(cfg: K3QNativeConfig) -> Path:
    path = checkpoint_archive_dir(cfg) / "manifest.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _state_file_paths(cfg: K3QNativeConfig) -> list[Path]:
    return [
        cfg.resolve(cfg.active_checkpoint),
        cfg.resolve(cfg.train_corpus_path),
        cfg.resolve(getattr(cfg, "validation_corpus_path", "data/validation_corpus.txt")),
        cfg.resolve(cfg.genome_pack_path),
        cfg.resolve(cfg.memory_meta_path),
        cfg.resolve(cfg.memory_vectors_path),
        cfg.resolve(getattr(cfg, "replay_last_new_samples_path", "data/replay/_last_new_samples.jsonl")),
    ]


def _relative_to_root(cfg: K3QNativeConfig, path: Path) -> str:
    root = Path(cfg.root_dir).resolve()
    try:
        return str(path.resolve().relative_to(root)).replace("\\", "/")
    except ValueError:
        return _safe_label(path.name)


def archive_active_checkpoint(cfg: K3QNativeConfig, label: str = "pre_train") -> CheckpointSnapshot:
    src = cfg.resolve(cfg.active_checkpoint)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe = _safe_label(label)
    dst = checkpoint_archive_dir(cfg) / f"{stamp}_{safe}{src.suffix or '.pt'}"
    snapshot = CheckpointSnapshot(
        path=str(dst),
        source=str(src),
        label=safe,
        created_at=_now(),
        existed=src.exists(),
        size=int(src.stat().st_size) if src.exists() else 0,
        sha256=_file_sha256(src) if src.exists() else "",
    )
    if src.exists():
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            _copy_file_atomic(src, dst)
        else:
            try:
                task = loop.create_task(_copy_file_atomic_async(src, dst))
                task.add_done_callback(_log_background_checkpoint_result)
            except Exception:
                logger.critical("archive_active_checkpoint: could not start async archive task", exc_info=True)
                _copy_file_atomic(src, dst)
    with checkpoint_manifest_path(cfg).open("a", encoding="utf-8") as f:
        f.write(json.dumps(snapshot.as_dict(), ensure_ascii=False) + "\n")
    return snapshot


def restore_checkpoint(cfg: K3QNativeConfig, snapshot: CheckpointSnapshot | str | Path) -> Dict[str, Any] | None:
    src = Path(snapshot.path if isinstance(snapshot, CheckpointSnapshot) else snapshot).resolve()
    dst = cfg.resolve(cfg.active_checkpoint)
    archive_root = checkpoint_archive_dir(cfg).resolve()
    if not src.is_relative_to(archive_root):
        return {"restored": False, "reason": f"Snapshot liegt außerhalb des Checkpoint-Archivs: {src}", "target": str(dst)}
    if not src.exists():
        return None
    if isinstance(snapshot, CheckpointSnapshot) and snapshot.existed:
        actual_size = int(src.stat().st_size)
        if int(snapshot.size or 0) != actual_size:
            raise ValueError(f"Checkpoint-Snapshot unvollstaendig: erwartet {snapshot.size} Bytes, gefunden {actual_size} Bytes")
        if snapshot.sha256:
            actual_sha = _file_sha256(src)
            if actual_sha != snapshot.sha256:
                raise ValueError(f"Checkpoint-Snapshot Hash-Mismatch: erwartet {snapshot.sha256}, gefunden {actual_sha}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    _copy_file_atomic(src, dst)
    return {"restored": True, "source": str(src), "target": str(dst), "restored_at": _now()}


def archive_training_state(cfg: K3QNativeConfig, label: str = "pre_train") -> TrainingStateSnapshot:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe = _safe_label(label)
    archive_dir = checkpoint_archive_dir(cfg) / f"{stamp}_{safe}_state"
    archive_dir.mkdir(parents=True, exist_ok=True)
    files: list[FileSnapshot] = []
    for src in _state_file_paths(cfg):
        rel = _relative_to_root(cfg, src)
        dst = archive_dir / (rel.replace("/", "__") + ".bak")
        snap = FileSnapshot(
            relative_path=rel,
            archive_path=str(dst),
            existed=src.exists(),
            size=int(src.stat().st_size) if src.exists() else 0,
        )
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        files.append(snap)
    state = TrainingStateSnapshot(path=str(archive_dir), label=safe, created_at=_now(), files=files)
    manifest = archive_dir / "state_manifest.json"
    manifest.write_text(json.dumps(state.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    with checkpoint_manifest_path(cfg).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"training_state": state.as_dict()}, ensure_ascii=False) + "\n")
    return state


def restore_training_state(cfg: K3QNativeConfig, snapshot: TrainingStateSnapshot | str | Path) -> Dict[str, Any]:
    if isinstance(snapshot, TrainingStateSnapshot):
        state = snapshot
    else:
        archive_dir = Path(snapshot)
        manifest = archive_dir / "state_manifest.json"
        if not manifest.exists():
            return {"restored": False, "reason": f"State-Manifest fehlt: {manifest}"}
        obj = json.loads(manifest.read_text(encoding="utf-8", errors="replace"))
        state = TrainingStateSnapshot(
            path=str(archive_dir),
            label=str(obj.get("label") or archive_dir.name),
            created_at=str(obj.get("created_at") or ""),
            files=[FileSnapshot(**f) for f in obj.get("files", [])],
        )
    restored: list[str] = []
    removed: list[str] = []
    missing: list[str] = []
    root = Path(cfg.root_dir).resolve()
    archive_root = Path(state.path).resolve()
    for file_snapshot in state.files:
        relative = Path(file_snapshot.relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            missing.append(f"Unsicherer Zielpfad: {file_snapshot.relative_path}")
            continue
        target = (root / relative).resolve()
        archive_path = Path(file_snapshot.archive_path).resolve()
        if not target.is_relative_to(root):
            missing.append(f"Zielpfad außerhalb des Projekts: {target}")
            continue
        if not archive_path.is_relative_to(archive_root):
            missing.append(f"Archivpfad außerhalb des Snapshots: {archive_path}")
            continue
        if file_snapshot.existed:
            if not archive_path.exists():
                missing.append(str(archive_path))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(archive_path, target)
            restored.append(str(target))
        elif target.exists():
            if target.is_file():
                target.unlink()
                removed.append(str(target))
    return {
        "restored": not missing,
        "state_path": state.path,
        "files_restored": restored,
        "files_removed": removed,
        "missing_archives": missing,
        "restored_at": _now(),
    }


def decide_gate(
    metrics: Dict[str, Any],
    *,
    min_autoeval: float = 0.68,
    min_release_stress: float = 0.95,
    min_known_chat_rate: float = 1.0,
    min_paraphrase_chat_rate: float = 1.0,
    min_novel_chat_rate: float = 0.75,
    previous_autoeval: Optional[float] = None,
    max_autoeval_drop: float = 0.02,
) -> GateDecision:
    reasons: list[str] = []
    autoeval = float(metrics.get("autoeval_score", 0.0) or 0.0)
    release = float(metrics.get("release_stress_score", 0.0) or 0.0)
    if autoeval < min_autoeval:
        reasons.append(f"AutoEval {autoeval:.3f} < Gate {min_autoeval:.3f}")
    if previous_autoeval is not None and autoeval < float(previous_autoeval) - max_autoeval_drop:
        reasons.append(f"AutoEval-Abfall {autoeval:.3f} gegen vorher {float(previous_autoeval):.3f}")
    if release < min_release_stress:
        reasons.append(f"Release-Stress {release:.3f} < Gate {min_release_stress:.3f}")
    prompt_summary = metrics.get("prompt_binding_summary") or {}
    for group, threshold in [
        ("known", min_known_chat_rate),
        ("paraphrase", min_paraphrase_chat_rate),
        ("novel", min_novel_chat_rate),
    ]:
        row = prompt_summary.get(group) or {}
        cases = int(row.get("cases", 0) or 0)
        if cases <= 0:
            reasons.append(f"Prompt-Benchmark-Gruppe fehlt: {group}")
            continue
        rate = float(row.get("chat_ok", 0) or 0) / max(1, cases)
        if rate < threshold:
            reasons.append(f"Prompt-Benchmark {group} Chat-OK {rate:.3f} < Gate {threshold:.3f}")
    return GateDecision(passed=not reasons, reasons=reasons, metrics=metrics)

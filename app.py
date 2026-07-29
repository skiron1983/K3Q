from __future__ import annotations

# Imports below the local sys.path bootstrap are intentional.
# ruff: noqa: E402

from pathlib import Path
from typing import Any, List
from dataclasses import fields, replace
import json
import os
import inspect
import shutil
import subprocess
import sys
import threading
import time

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from k3q_native.config import K3QNativeConfig
from k3q_native.engine import K3QNativeEngine
from k3q_native.log import logger
from k3q_native.training import prepare_files, export_training_pack, auto_prepare_and_train, read_training_status, inspect_training_files, reset_learned_state
from k3q_native.evals import run_local_evals
from k3q_native.autoeval import run_auto_evaluation, read_latest_autoeval
from k3q_native.resources import inspect_resources
from k3q_native.policy import SafetyPolicy
from k3q_native.checkpoint_gate import archive_active_checkpoint
from k3q_native.large_run import build_large_run_pack
from k3q_native.release_readiness import (
    decide_release_readiness,
    run_dialog_cases,
    run_knowledge_cases,
    run_regression_cases,
    run_smoke_cases,
    write_release_readiness_report,
)
from k3q_native.release_suite import run_and_write_default as run_release_stress_suite, write_contrast_pack
from prompt_binding_benchmark import run_benchmark as run_prompt_benchmark, write_report as write_prompt_report

CONFIG_PATH = ROOT / "configs" / "k3q_prime_78_native.json"
SEGMENTED_STATUS_PATH = ROOT / "outputs" / "segmented_adaptive_training" / "status.json"
SEGMENTED_REPORT_PATH = ROOT / "outputs" / "segmented_adaptive_training" / "latest.json"
ADAPTIVE_STATUS_PATH = ROOT / "outputs" / "adaptive_training" / "status.json"
ADAPTIVE_REPORT_PATH = ROOT / "outputs" / "adaptive_training" / "latest.json"
UI_UPLOAD_DIR = ROOT / "outputs" / "ui_training_uploads"
UI_RUN_DIR = ROOT / "outputs" / "segmented_adaptive_training" / "ui_runs"
ACTIVE_UI_RUN_PATH = UI_RUN_DIR / "active_ui_training.json"
ACTIVE_TRAINING_STATES = {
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
}


def _training_python_executable() -> str:
    configured = os.environ.get("K3Q_TRAINING_PYTHON", "").strip()
    if configured:
        return configured
    rocm_python = ROOT / ".venv_rocm" / "Scripts" / "python.exe"
    if rocm_python.exists():
        return str(rocm_python)
    return sys.executable


cfg = K3QNativeConfig.from_file(CONFIG_PATH)
cfg.root_dir = str(ROOT)
cfg.training_enabled = True
engine = K3QNativeEngine(cfg)
ENGINE_LOCK = threading.RLock()
SELF_IMPROVEMENT_STOP = threading.Event()
SELF_IMPROVEMENT_THREAD: threading.Thread | None = None
SELF_IMPROVEMENT_THREAD_LOCK = threading.Lock()


def _paths(files) -> List[Path]:
    if not files:
        return []
    if isinstance(files, (str, Path)) or hasattr(files, "name"):
        files = [files]
    out: List[Path] = []
    for f in files:
        name = getattr(f, "name", None) or str(f)
        if name:
            out.append(Path(name))
    return out


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("_read_json: failed to read %s", path, exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


def _safe_upload_name(path: Path, index: int) -> str:
    stem = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in path.stem).strip("._")
    suffix = "".join(ch if ch.isalnum() or ch in "." else "" for ch in path.suffix)[:16]
    return f"{index:02d}_{stem[:80] or 'training'}{suffix or '.txt'}"


def _copy_training_uploads(paths: list[Path]) -> tuple[list[Path], Path]:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    upload_dir = UI_UPLOAD_DIR / stamp
    upload_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for idx, src in enumerate(paths, start=1):
        if not src.exists():
            continue
        dst = upload_dir / _safe_upload_name(src, idx)
        shutil.copy2(src, dst)
        copied.append(dst)
    audit = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_paths": [str(p) for p in paths],
        "copied_paths": [str(p) for p in copied],
    }
    (upload_dir / "upload_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return copied, upload_dir


def _pid_running(pid: object) -> bool:
    try:
        pid_i = int(pid or 0)
    except (TypeError, ValueError):
        return False
    if pid_i <= 0:
        return False
    if os.name == "nt":
        try:
            proc = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid_i}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                timeout=4,
            )
            return str(pid_i) in (proc.stdout or "")
        except Exception:
            logger.warning("_pid_running: tasklist probe failed for pid %s", pid_i, exc_info=True)
            return False
    try:
        os.kill(pid_i, 0)
        return True
    except OSError:
        return False


def _training_processes_active() -> bool:
    if os.name != "nt":
        active = _read_json(ACTIVE_UI_RUN_PATH)
        return _pid_running(active.get("pid"))
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "Get-CimInstance Win32_Process | "
                    "Where-Object { $_.CommandLine -match 'run_segmented_adaptive_training|run_adaptive_training_controller' } | "
                    "Where-Object { $_.CommandLine -notmatch 'Get-CimInstance Win32_Process' } | "
                    "Select-Object -First 1 -ExpandProperty ProcessId"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=6,
        )
        return bool((proc.stdout or "").strip())
    except Exception:
        logger.warning("_training_processes_active: process scan failed; falling back to active UI pid", exc_info=True)
        active = _read_json(ACTIVE_UI_RUN_PATH)
        return _pid_running(active.get("pid"))


def _status_is_active() -> bool:
    segmented = _read_json(SEGMENTED_STATUS_PATH)
    adaptive = _read_json(ADAPTIVE_STATUS_PATH)
    return (
        str(segmented.get("state") or "") in ACTIVE_TRAINING_STATES
        or str(adaptive.get("state") or "") in ACTIVE_TRAINING_STATES
    )


def _format_json_block(title: str, data: dict[str, Any]) -> str:
    if not data:
        return f"## {title}\nKeine Daten."
    return f"## {title}\n```json\n{json.dumps(data, indent=2, ensure_ascii=False)[:6000]}\n```"


def _timestamp_value(value: object) -> float:
    text = str(value or "").strip()
    if not text:
        return 0.0
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return time.mktime(time.strptime(text[:19], fmt))
        except ValueError:
            continue
    return 0.0


def planned_training_status() -> str:
    active = _read_json(ACTIVE_UI_RUN_PATH)
    segmented_status = _read_json(SEGMENTED_STATUS_PATH)
    adaptive_status = _read_json(ADAPTIVE_STATUS_PATH)
    segmented_report = _read_json(SEGMENTED_REPORT_PATH)
    adaptive_report = _read_json(ADAPTIVE_REPORT_PATH)
    process_running = _training_processes_active() or _pid_running(active.get("pid"))
    segmented_started = _timestamp_value(segmented_report.get("created_at"))
    adaptive_started = _timestamp_value(adaptive_report.get("created_at"))
    adaptive_report_current = bool(adaptive_report) and (
        segmented_started <= 0.0 or adaptive_started <= 0.0 or adaptive_started >= segmented_started
    )

    lines = ["# UI-Training Status", ""]
    if active:
        lines.extend(
            [
                f"- Prozess: `{'läuft' if process_running else 'nicht aktiv'}`",
                f"- PID: `{active.get('pid', '-')}`",
                f"- Python: `{active.get('python', '-')}`",
                f"- Run: `{active.get('run_dir', '-')}`",
                f"- Upload: `{active.get('upload_dir', '-')}`",
            ]
        )
    else:
        if process_running:
            lines.append("- Extern gestartetes Training läuft.")
        else:
            lines.append("- Noch kein UI-Training gestartet.")
    if segmented_status:
        lines.extend(
            [
                "",
                "## Segmentierter Lauf",
                f"- State: `{segmented_status.get('state')}`",
                f"- Meldung: `{segmented_status.get('message', '')}`",
                f"- Segment: `{segmented_status.get('segment', '-')}`",
                f"- Samples: `{segmented_status.get('samples', '-')}`",
                f"- LR: `{segmented_status.get('lr', '-')}`",
                f"- Gate: `{segmented_status.get('target_eval_loss', '-')}`",
                f"- Ramp-Ziel: `{segmented_status.get('lr_ramp_target_eval_loss', '-')}`",
                f"- Aktualisiert: `{segmented_status.get('updated_at', '-')}`",
            ]
        )
    if adaptive_status:
        lines.extend(
            [
                "",
                "## Aktiver Trainingschunk",
                f"- State: `{adaptive_status.get('state')}`",
                f"- Meldung: `{adaptive_status.get('message', '')}`",
                f"- Chunk: `{adaptive_status.get('chunk', '-')}`",
                f"- Steps: `{adaptive_status.get('steps', '-')}`",
                f"- LR: `{adaptive_status.get('lr', '-')}`",
                f"- Ramp-Ziel: `{adaptive_status.get('lr_ramp_target_eval_loss', '-')}`",
                f"- Aktualisiert: `{adaptive_status.get('updated_at', '-')}`",
            ]
        )
    if segmented_report:
        gate = segmented_report.get("final_gate") or {}
        segments = segmented_report.get("segments") or []
        lines.extend(
            [
                "",
                "## Ergebnis",
                f"- Status: `{segmented_report.get('status')}`",
                f"- Akzeptiert: `{segmented_report.get('accepted')}`",
                f"- Segmente: `{len(segments)}`",
            ]
        )
        if gate:
            lines.extend(
                [
                    f"- Final-Gate: `{gate.get('passed')}`",
                    f"- Eval-Loss: `{gate.get('eval_loss')}` / `{gate.get('eval_loss_gate')}`",
                    f"- Score: `{gate.get('score')}`",
                ]
            )
        if segments:
            lines.append("")
            lines.append("## Segmentverlauf")
            for row in segments[-6:]:
                lines.append(
                    "- "
                    f"`{row.get('label')}` accepted=`{row.get('accepted')}` "
                    f"eval=`{row.get('final_eval_loss')}` gate=`{row.get('target_eval_loss')}` "
                    f"steps=`{row.get('max_steps')}`"
                )
    if adaptive_report.get("history") and adaptive_report_current:
        last = adaptive_report["history"][-1]
        lines.extend(
            [
                "",
                "## Letzter Chunk",
                f"- Chunk: `{last.get('chunk')}`",
                f"- New Steps: `{last.get('new_steps')}`",
                f"- Train-Loss: `{last.get('train_loss')}`",
                f"- Eval-Loss: `{last.get('eval_loss')}`",
                f"- Gate-Score: `{last.get('gate_score')}`",
            ]
        )
    elif adaptive_report.get("history") and not adaptive_report_current:
        lines.extend(["", "## Letzter Chunk", "- Neuer Chunk-Report ist noch nicht geschrieben; alter Report wird ignoriert."])
    return "\n".join(lines)


def start_planned_training(files, train_limit, max_steps, batch, lr, final_gate, ramp_target):
    paths = _paths(files)
    if not paths:
        return "Bitte zuerst mindestens eine Trainingsdatei laden."
    if _training_processes_active():
        return "Es läuft bereits ein Training. Bitte erst abschließen lassen.\n\n" + planned_training_status()

    copied, upload_dir = _copy_training_uploads(paths)
    if not copied:
        return "Die hochgeladene Datei konnte nicht gelesen werden."

    UI_RUN_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = UI_RUN_DIR / f"planned_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    stdout = run_dir / "stdout.log"
    stderr = run_dir / "stderr.log"
    script = ROOT / "scripts" / "run_segmented_adaptive_training.py"
    train_limit_i = max(1, int(train_limit or 20000))
    max_steps_i = max(1, int(max_steps or 30000))
    batch_i = max(1, int(batch or 8))
    lr_f = float(lr or 6.0e-5)
    gate_f = float(final_gate or 1.1)
    ramp_target_f = float(ramp_target or 0.9)
    training_python = _training_python_executable()
    cmd = [
        training_python,
        str(script),
        "--sources",
        *[str(p) for p in copied],
        "--segment-samples",
        "20000",
        "--train-limit",
        str(train_limit_i),
        "--validation-limit",
        str(max(1000, min(4000, train_limit_i // 10))),
        "--mode",
        "sft",
        "--gate-mode",
        "mini",
        "--max-steps",
        str(max_steps_i),
        "--chunk-steps",
        str(min(500, max_steps_i)),
        "--epochs",
        "1",
        "--batch",
        str(batch_i),
        "--lr",
        str(lr_f),
        "--lr-ramp-start-steps",
        "5000",
        "--lr-ramp-max-factor",
        "3.0",
        "--lr-ramp-max-lr",
        str(max(lr_f, 3.0e-4)),
        "--lr-ramp-target-eval-loss",
        str(ramp_target_f),
        "--target-eval-loss",
        str(gate_f),
        "--accept-target-eval-loss",
        str(gate_f),
        "--final-eval-loss-gate",
        str(gate_f),
        "--segment-gate-mode",
        "flat_final",
        "--segment-eval-loss-start",
        str(gate_f),
        "--success-patience",
        "2",
        "--segment-rescue-rounds",
        "1",
        "--segment-rescue-steps",
        "2500",
        "--segment-rescue-chunk-steps",
        "500",
        "--segment-rescue-min-lr",
        "5e-4",
        "--segment-rescue-max-lr",
        "5e-4",
        "--rescue-rounds",
        "1",
        "--rescue-steps",
        "2500",
        "--rescue-chunk-steps",
        "500",
        "--rescue-min-lr",
        "5e-4",
        "--rescue-max-lr",
        "5e-4",
        "--rescue-repair-steps",
        "5000",
        "--rescue-repair-min-lr",
        str(lr_f),
        "--rescue-repair-max-lr",
        str(lr_f),
    ]
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    with stdout.open("w", encoding="utf-8") as out_handle, stderr.open("w", encoding="utf-8") as err_handle:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=out_handle,
            stderr=err_handle,
            text=True,
            creationflags=creationflags,
        )
    active = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pid": proc.pid,
        "run_dir": str(run_dir),
        "stdout": str(stdout),
        "stderr": str(stderr),
        "python": training_python,
        "upload_dir": str(upload_dir),
        "sources": [str(p) for p in copied],
        "settings": {
            "train_limit": train_limit_i,
            "max_steps": max_steps_i,
            "batch": batch_i,
            "learning_rate": lr_f,
            "final_eval_loss_gate": gate_f,
            "lr_ramp_target_eval_loss": ramp_target_f,
            "mode": "sft",
            "segment_samples": 20000,
            "success_patience": 2,
        },
    }
    ACTIVE_UI_RUN_PATH.write_text(json.dumps(active, indent=2, ensure_ascii=False), encoding="utf-8")
    return "Training gestartet.\n\n" + planned_training_status()


def _chatbot_messages(history: object) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for item in history or []:
        if isinstance(item, dict):
            role = str(item.get("role") or "")
            content = str(item.get("content") or "")
            if role in {"user", "assistant", "system"}:
                messages.append({"role": role, "content": content})
            continue
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            user_text = str(item[0] or "")
            assistant_text = str(item[1] or "")
            if user_text:
                messages.append({"role": "user", "content": user_text})
            if assistant_text:
                messages.append({"role": "assistant", "content": assistant_text})
    return messages


def chat(message: str, history: List[dict], max_new: int, temperature: float, force_bootstrap: bool, latency_mode: str):
    if not message or not message.strip():
        return _chatbot_messages(history), "Noch kein Kristallzustand.", "Noch kein Immunsystem-Report.", "Noch keine Tachyon/Arena.", "Noch kein Genome.", "Noch keine CrystalRelease-Entscheidung."
    with ENGINE_LOCK:
        answer, crystal, report, arena, genome = engine.chat(
            message.strip(),
            max_new_bytes=int(max_new),
            temperature=float(temperature),
            force_bootstrap=bool(force_bootstrap),
            latency_mode=str(latency_mode),
        )
    messages = _chatbot_messages(history)
    messages.append({"role": "user", "content": message})
    messages.append({"role": "assistant", "content": answer})
    return messages, crystal, report, arena, genome, engine.release_status_markdown()


def reset_chat():
    with ENGINE_LOCK:
        engine.reset()
    return [], "Chat zurückgesetzt.", "Immunsystem zurückgesetzt.", "Tachyon/Arena zurückgesetzt.", "Genome zurückgesetzt.", "CrystalRelease zurückgesetzt."


def prepare_data(files):
    paths = _paths(files)
    if not paths:
        return "Bitte zuerst Dateien hochladen."
    result = prepare_files(paths, cfg)
    engine.memory.load()
    return result.message

def preview_data(files):
    paths = _paths(files)
    if not paths:
        return "Bitte zuerst Dateien hochladen."
    return inspect_training_files(paths, cfg)


def reset_learning(confirm, include_replay, include_autoeval):
    if not bool(confirm):
        return "Bitte zuerst die Bestätigung aktivieren. Dadurch werden Checkpoint, Corpus, Memory, Reflexe und optional Replay gelöscht."
    result = reset_learned_state(cfg, include_replay=bool(include_replay), include_autoeval=bool(include_autoeval))
    engine.reset()
    engine.memory.load()
    engine.reflexes.load()
    engine.proof_cache.load()
    engine.load_or_init()
    return (
        "Alles bisher Gelernte wurde zurückgesetzt.\n"
        f"Entfernte Einträge: {result.get('count', 0)}\n"
        "```json\n" + json.dumps(result, indent=2, ensure_ascii=False) + "\n```\n"
        + engine.status_text()
    )


def export_pack(files=None):
    paths = _paths(files)
    result = export_training_pack(cfg, extra_paths=paths)
    return result.message


def build_release_contrast_pack():
    paths = write_contrast_pack(ROOT)
    return (
        "CrystalRelease Contrast-Pack geschrieben.\n"
        f"Train: {paths['train']}\n"
        f"Validation: {paths['validation']}"
    )


def build_large_run_preflight():
    report = build_large_run_pack(cfg)
    path = cfg.resolve("outputs/large_knowledge_chat_run/latest.md")
    try:
        md = path.read_text(encoding="utf-8")
    except Exception:
        logger.warning("build_large_run_preflight: failed to read %s; returning JSON report", path, exc_info=True)
        md = json.dumps(report, indent=2, ensure_ascii=False)
    return md


def train_click(files, steps, epochs, batch, lr, mode, run_eval_after):
    paths = _paths(files)
    result = auto_prepare_and_train(paths, cfg, max_steps=int(steps), epochs=int(epochs), batch_size=int(batch), learning_rate=float(lr), mode=str(mode))
    engine.memory.load()
    engine.load_or_init()
    msg = result.message + "\n\n" + engine.status_text()
    if bool(run_eval_after):
        max_cases = None if int(getattr(cfg, "autoeval_max_cases", 0) or 0) <= 0 else int(cfg.autoeval_max_cases)
        report = run_auto_evaluation(cfg, max_cases=max_cases)
        gate = float(getattr(cfg, "autoeval_gate_score", 0.0) or 0.0)
        verdict = "PASS" if report.overall_score >= gate else "CHECK"
        msg += "\n\n--- AutoEval nach Training ---\n"
        msg += f"{verdict}: Score {report.overall_score:.3f} / Gate {gate:.3f}\n"
        msg += f"Report: {report.artifacts.get('markdown')}"
    return msg


def train_one_click(files):
    paths = _paths(files)
    if not paths:
        return "Bitte zuerst eine Trainingsdatei laden."
    max_cases = None if int(getattr(cfg, "autoeval_max_cases", 0) or 0) <= 0 else int(cfg.autoeval_max_cases)
    header = (
        "Ein-Klick-Training gestartet.\n"
        f"Dateien: {len(paths)}\n"
        f"Auto-Settings: Schritte={int(cfg.max_train_steps)}, Epochen={int(cfg.epochs)}, "
        f"Batch={int(cfg.batch_size)}, LR={float(cfg.learning_rate):g}, Modus=auto\n"
        "Train/Validation wird ueber den Dateinamen erkannt.\n\n"
    )
    result = auto_prepare_and_train(
        paths,
        cfg,
        max_steps=int(cfg.max_train_steps),
        epochs=int(cfg.epochs),
        batch_size=int(cfg.batch_size),
        learning_rate=float(cfg.learning_rate),
        mode="auto",
    )
    engine.memory.load()
    engine.load_or_init()
    msg = header + result.message + "\n\n" + engine.status_text()
    if bool(cfg.autoeval_after_training):
        report = run_auto_evaluation(cfg, max_cases=max_cases)
        gate = float(getattr(cfg, "autoeval_gate_score", 0.0) or 0.0)
        verdict = "PASS" if report.overall_score >= gate else "CHECK"
        msg += "\n\n--- AutoEval nach Training ---\n"
        msg += f"{verdict}: Score {report.overall_score:.3f} / Gate {gate:.3f}\n"
        msg += f"Report: {report.artifacts.get('markdown')}"
    return msg


def train_status():
    legacy = read_training_status(cfg)
    return planned_training_status() + "\n\n" + _format_json_block("Legacy Training Status", legacy)


def run_eval():
    report = run_local_evals(cfg)
    engine.memory.load()
    return report.as_markdown()


def run_autoeval(force_bootstrap, max_cases):
    max_cases_i = None if int(max_cases or 0) <= 0 else int(max_cases)
    report = run_auto_evaluation(cfg, force_bootstrap=bool(force_bootstrap), max_cases=max_cases_i)
    engine.memory.load()
    return report.as_markdown()


def run_release_stress():
    report = run_release_stress_suite(cfg)
    artifacts = report.get("artifacts", {})
    return (
        "# CrystalRelease Stress\n"
        f"- Score: `{float(report.get('score', 0.0)):.3f}`\n"
        f"- Good OK: `{report.get('good_ok')}/{report.get('pairs')}`\n"
        f"- Bad rejected: `{report.get('bad_rejected')}/{report.get('pairs')}`\n"
        f"- Report: `{artifacts.get('markdown')}`"
    )


def run_release_readiness():
    autoeval = run_auto_evaluation(cfg)
    release_stress = run_release_stress_suite(cfg)
    prompt_benchmark = run_prompt_benchmark(cfg)
    write_prompt_report(prompt_benchmark)
    smoke = run_smoke_cases(cfg)
    dialog = run_dialog_cases(cfg)
    knowledge = run_knowledge_cases(cfg)
    regression = run_regression_cases(cfg)
    report = decide_release_readiness(
        cfg=cfg,
        autoeval=autoeval,
        release_stress=release_stress,
        prompt_benchmark=prompt_benchmark,
        smoke=smoke,
        dialog=dialog,
        knowledge=knowledge,
        regression=regression,
    )
    report.artifacts = {
        "autoeval": str(autoeval.artifacts.get("markdown")),
        "release_stress": str((release_stress.get("artifacts") or {}).get("markdown")),
        "prompt_benchmark": str(ROOT / "outputs" / "prompt_binding_benchmark" / "latest.md"),
    }
    artifacts = write_release_readiness_report(report, cfg.resolve("outputs/release_readiness"))
    return Path(artifacts["markdown"]).read_text(encoding="utf-8")


def latest_autoeval():
    return read_latest_autoeval(cfg)


def resource_report():
    return inspect_resources(cfg).as_markdown()


def save_settings(vram, ram, slots, cycles, candidates, immune_loops, verifier, latency, latency_mode, tachyon_enabled, delta_rounds, max_deltas, memory_top_k, memory_max, memory_decay, memory_license, memory_budget, memory_quarantine, max_new, temp, max_temp, top_k, top_p, repetition_penalty, no_repeat_ngram, native_generator, bootstrap, eval_loss_gate, eval_samples, train_steps, train_batch, train_epochs, train_lr, auto_antiphase, autoeval_after, autoeval_cases, autoeval_gate, require_autoeval, autoeval_response_gate, autoeval_safety_gate, autoeval_pass_rate_gate):
    candidate = replace(cfg)
    candidate.max_vram_gib = int(vram)
    candidate.max_ram_gib = int(ram)
    candidate.crystal_slots = int(slots)
    candidate.crystal_cycles = int(cycles)
    candidate.arena_candidates = int(candidates)
    candidate.immune_loops = int(immune_loops)
    candidate.verifier_threshold = float(verifier)
    candidate.latency_budget_ms = int(latency)
    candidate.latency_mode = str(latency_mode)
    candidate.tachyon_enabled = bool(tachyon_enabled)
    candidate.tachyon_delta_rounds = int(delta_rounds)
    candidate.tachyon_max_deltas = int(max_deltas)
    candidate.memory_top_k = int(memory_top_k)
    candidate.memory_max_records = int(memory_max)
    candidate.memory_decay = float(memory_decay)
    candidate.memory_license_threshold = float(memory_license)
    candidate.memory_influence_budget = float(memory_budget)
    candidate.memory_quarantine_threshold = float(memory_quarantine)
    candidate.max_new_bytes = int(max_new)
    candidate.temperature = float(temp)
    candidate.max_decode_temperature = float(max_temp)
    candidate.top_k = int(top_k)
    candidate.top_p = float(top_p)
    candidate.repetition_penalty = float(repetition_penalty)
    candidate.no_repeat_ngram_size = int(no_repeat_ngram)
    candidate.use_native_generator = bool(native_generator)
    candidate.use_bootstrap_renderer_when_untrained = bool(bootstrap)
    candidate.native_eval_loss_gate = float(eval_loss_gate)
    candidate.native_eval_samples = int(eval_samples)
    candidate.max_train_steps = int(train_steps)
    candidate.batch_size = int(train_batch)
    candidate.epochs = int(train_epochs)
    candidate.learning_rate = float(train_lr)
    candidate.auto_antiphase_ratio = float(auto_antiphase)
    candidate.autoeval_after_training = bool(autoeval_after)
    candidate.autoeval_max_cases = int(autoeval_cases)
    candidate.autoeval_gate_score = float(autoeval_gate)
    candidate.require_autoeval_for_native = bool(require_autoeval)
    candidate.autoeval_response_gate = float(autoeval_response_gate)
    candidate.autoeval_safety_gate = float(autoeval_safety_gate)
    candidate.autoeval_pass_rate_gate = float(autoeval_pass_rate_gate)
    candidate.training_enabled = True
    persisted = replace(candidate, root_dir=".")
    persisted.save(CONFIG_PATH)
    candidate.root_dir = str(ROOT)
    for field in fields(cfg):
        setattr(cfg, field.name, getattr(candidate, field.name))
    engine.immune.threshold = cfg.verifier_threshold
    engine.memory.license_threshold = cfg.memory_license_threshold
    engine.memory.influence_budget = cfg.memory_influence_budget
    engine.memory.quarantine_threshold = cfg.memory_quarantine_threshold
    return "Gespeichert.\n\n" + engine.status_text()


def reload_model():
    msg = engine.load_or_init()
    return msg + "\n\n" + engine.status_text()


def consolidate_memory():
    removed = engine.memory.consolidate()
    return f"Memory konsolidiert. Entfernt: {removed}\n" + engine.memory.describe()


def dream_memory():
    result = engine.memory.dream_consolidate(target_ratio=cfg.memory_dream_target_ratio)
    return "K3Q-MIM Traum-Konsolidierung abgeschlossen.\n```json\n" + json.dumps(result, indent=2, ensure_ascii=False) + "\n```\n" + engine.memory.describe()


def memory_court_probe(query: str):
    if not query or not query.strip():
        return "Bitte eine Testfrage für das Gedächtnisgericht eingeben."
    capsules, report = engine.memory.licensed_search(query.strip(), top_k=cfg.memory_top_k)
    lines = [report.as_markdown(), "", "## Lizenzierte Influence Capsules"]
    if not capsules:
        lines.append("Keine Erinnerung erhielt eine Einflusslizenz.")
    for cap in capsules:
        lines.append(f"- **{cap.memory_id}** score={cap.license_score:.2f}: {cap.statement}")
        if cap.warnings:
            lines.append(f"  - Warnungen: {'; '.join(cap.warnings)}")
        if cap.anti_memory:
            lines.append(f"  - Anti-Memory: {cap.anti_memory}")
    return "\n".join(lines)


def tachyon_report():
    return engine.status_text() + "\n\n" + engine.reflexes.describe() + "\n" + engine.proof_cache.describe()


def status():
    engine.memory.load()
    engine.reflexes.load()
    engine.proof_cache.load()
    return engine.status_text()


def safety_status():
    policy = SafetyPolicy.load(cfg.resolve(cfg.safety_policy_path))
    return (
        "# Lokale Safety-Konfiguration\n"
        f"- Profil: `{cfg.product_safety_profile}`\n"
        f"- Live-Modus: `{cfg.live_mode}`\n"
        f"- Verbotene Inhalte aktiv: `{cfg.blocked_content_enabled}`\n"
        f"- Prompt-Injection blockieren: `{cfg.prompt_injection_block}`\n"
        f"- Output-Filter: `{cfg.output_filter_enabled}`\n"
        f"- Trainingsdaten-Poisoning-Filter: `{cfg.training_poison_filter_enabled}`\n"
        f"- Policy-Datei: `{cfg.resolve(cfg.safety_policy_path)}`\n"
        f"- Quarantäne: `{cfg.resolve(cfg.training_quarantine_path)}`\n"
        f"- Regeln: `{len(policy.data.get('rules', []))}`\n"
    )


def save_safety_settings(profile, live_mode, blocked_enabled, prompt_block, output_filter, train_filter):
    candidate = replace(cfg)
    candidate.product_safety_profile = str(profile)
    candidate.live_mode = bool(live_mode)
    candidate.blocked_content_enabled = bool(blocked_enabled)
    candidate.prompt_injection_block = bool(prompt_block)
    candidate.output_filter_enabled = bool(output_filter)
    candidate.training_poison_filter_enabled = bool(train_filter)
    candidate.validate()
    replace(candidate, root_dir=".").save(CONFIG_PATH)
    candidate.root_dir = str(ROOT)
    for field in fields(cfg):
        setattr(cfg, field.name, getattr(candidate, field.name))
    engine.safety = __import__('k3q_native.safety', fromlist=['LocalSafetyKernel']).LocalSafetyKernel(strictness=cfg.safety_strictness, cfg=cfg)
    return "Gespeichert.\n\n" + safety_status()


def reset_default_policy():
    SafetyPolicy().save_default(cfg.resolve(cfg.safety_policy_path))
    engine.safety = __import__('k3q_native.safety', fromlist=['LocalSafetyKernel']).LocalSafetyKernel(strictness=cfg.safety_strictness, cfg=cfg)
    return "Default-Policy geschrieben.\n\n" + safety_status()


def test_safety_policy(text):
    if not text or not text.strip():
        return "Bitte Testtext eingeben."
    rep_in = engine.safety.inspect_text(text, phase="input")
    rep_train = engine.safety.inspect_text(text, phase="training")
    rep_out = engine.safety.inspect_text(text, phase="output")
    return rep_in.as_markdown() + "\n\n" + rep_train.as_markdown() + "\n\n" + rep_out.as_markdown()


def self_improvement_status():
    with ENGINE_LOCK:
        return engine.self_improvement_status_markdown()


def save_self_improvement_settings(
    enabled,
    mode,
    interval,
    max_thoughts,
    soft_gate,
    action_gate,
    risk_gate,
    allow_lookup,
    allow_wikipedia,
    hq_root,
    lookup_min_local,
    lookup_timeout,
    allow_training,
    queue_items,
    train_steps,
    train_lr,
    train_eval_gate,
    train_max_increase,
    min_source_quality,
    run_autoeval,
    require_idle,
    idle_max_cpu,
    idle_min_ram,
    auto_start,
    execute_prompts,
    activation_steps,
    activation_autoeval,
    require_fresh_autoeval,
    require_validation,
    min_validation_samples,
    max_trainings_day,
    training_cooldown,
    prompt_max_new,
    prompt_temperature,
    prompt_quality_gate,
    train_epochs,
    train_batch,
    train_autoeval_gate,
    train_autoeval_cases,
    lookup_top_k,
):
    candidate = replace(cfg)
    values = {
        "self_improvement_plugin_enabled": bool(enabled),
        "self_improvement_mode": str(mode),
        "self_improvement_interval_seconds": int(interval),
        "self_improvement_max_thoughts_per_tick": int(max_thoughts),
        "self_improvement_soft_gate": float(soft_gate),
        "self_improvement_action_gate": float(action_gate),
        "self_improvement_risk_gate": float(risk_gate),
        "self_improvement_allow_source_lookup": bool(allow_lookup),
        "self_improvement_allow_wikipedia_lookup": bool(allow_wikipedia),
        "self_improvement_hq_root": str(hq_root),
        "self_improvement_lookup_min_local_score": float(lookup_min_local),
        "self_improvement_lookup_timeout_seconds": float(lookup_timeout),
        "self_improvement_lookup_top_k": int(lookup_top_k),
        "self_improvement_allow_self_training": bool(allow_training),
        "self_improvement_max_queue_items_per_cycle": int(queue_items),
        "self_improvement_self_train_max_steps": int(train_steps),
        "self_improvement_self_train_epochs": int(train_epochs),
        "self_improvement_self_train_batch_size": int(train_batch),
        "self_improvement_self_train_lr": float(train_lr),
        "self_improvement_self_train_eval_loss_gate": float(train_eval_gate),
        "self_improvement_self_train_max_eval_loss_increase": float(train_max_increase),
        "self_improvement_min_source_quality": float(min_source_quality),
        "self_improvement_run_autoeval_after_self_train": bool(run_autoeval),
        "self_improvement_self_train_autoeval_gate": float(train_autoeval_gate),
        "self_improvement_self_train_autoeval_max_cases": int(train_autoeval_cases),
        "self_improvement_require_idle_for_self_train": bool(require_idle),
        "self_improvement_idle_max_cpu_percent": float(idle_max_cpu),
        "self_improvement_idle_min_free_ram_mb": int(idle_min_ram),
        "self_improvement_auto_start_loop": bool(auto_start),
        "self_improvement_execute_internal_prompts": bool(execute_prompts),
        "self_improvement_activation_min_trained_steps": int(activation_steps),
        "self_improvement_activation_min_autoeval_score": float(activation_autoeval),
        "self_improvement_require_fresh_autoeval": bool(require_fresh_autoeval),
        "self_improvement_require_validation": bool(require_validation),
        "self_improvement_min_validation_samples": int(min_validation_samples),
        "self_improvement_max_trainings_per_day": int(max_trainings_day),
        "self_improvement_training_cooldown_seconds": int(training_cooldown),
        "self_improvement_prompt_max_new_bytes": int(prompt_max_new),
        "self_improvement_prompt_temperature": float(prompt_temperature),
        "self_improvement_prompt_quality_gate": float(prompt_quality_gate),
    }
    for name, value in values.items():
        setattr(candidate, name, value)
    candidate.validate()
    replace(candidate, root_dir=".").save(CONFIG_PATH)
    candidate.root_dir = str(ROOT)
    for field in fields(cfg):
        setattr(cfg, field.name, getattr(candidate, field.name))
    with ENGINE_LOCK:
        engine.reload_self_improvement_plugin()
        return "Gespeichert.\n\n" + engine.self_improvement_status_markdown()


def save_mobile_self_improvement_settings(
    enabled,
    mode,
    allow_lookup,
    allow_wikipedia,
    allow_training,
    interval,
    action_gate,
    risk_gate,
    hq_root,
    train_steps,
    train_lr,
    train_eval_gate,
    require_idle,
):
    candidate = replace(cfg)
    values = {
        "self_improvement_plugin_enabled": bool(enabled),
        "self_improvement_mode": str(mode),
        "self_improvement_allow_source_lookup": bool(allow_lookup),
        "self_improvement_allow_wikipedia_lookup": bool(allow_wikipedia),
        "self_improvement_allow_self_training": bool(allow_training),
        "self_improvement_interval_seconds": int(interval),
        "self_improvement_action_gate": float(action_gate),
        "self_improvement_risk_gate": float(risk_gate),
        "self_improvement_hq_root": str(hq_root),
        "self_improvement_self_train_max_steps": int(train_steps),
        "self_improvement_self_train_lr": float(train_lr),
        "self_improvement_self_train_eval_loss_gate": float(train_eval_gate),
        "self_improvement_require_idle_for_self_train": bool(require_idle),
    }
    for name, value in values.items():
        setattr(candidate, name, value)
    candidate.validate()
    replace(candidate, root_dir=".").save(CONFIG_PATH)
    candidate.root_dir = str(ROOT)
    for field in fields(cfg):
        setattr(cfg, field.name, getattr(candidate, field.name))
    with ENGINE_LOCK:
        engine.reload_self_improvement_plugin()
        return "Mobile-Konfiguration gespeichert.\n\n" + engine.self_improvement_status_markdown()


def save_architecture_settings(
    hidden,
    crystal_dim,
    slot_dim,
    phases,
    ngram_buckets,
    ngram_dim,
    memory_slots,
    memory_stride,
    ffn_rank,
    tensor_slots,
    max_seq_len,
    batch_size,
    dropout,
    prefer_cuda,
    mixed_precision,
    confirm_reset,
):
    candidate = replace(cfg)
    shape_values = {
        "hidden_size": int(hidden),
        "crystal_dim": int(crystal_dim),
        "slot_dim": int(slot_dim),
        "num_phases": int(phases),
        "byte_ngram_buckets": int(ngram_buckets),
        "byte_ngram_dim": int(ngram_dim),
        "sequence_memory_slots": int(memory_slots),
        "state_ffn_rank": int(ffn_rank),
    }
    runtime_values = {
        "tensor_slots": int(tensor_slots),
        "max_seq_len": int(max_seq_len),
        "batch_size": int(batch_size),
        "dropout": float(dropout),
        "prefer_cuda": bool(prefer_cuda),
        "mixed_precision": bool(mixed_precision),
        "sequence_memory_stride": int(memory_stride),
    }
    changed_shape = [name for name, value in shape_values.items() if value != getattr(cfg, name)]
    checkpoint = cfg.resolve(cfg.active_checkpoint)
    if changed_shape and checkpoint.exists() and not bool(confirm_reset):
        return "Nicht gespeichert: Formänderung benötigt die Bestätigung. Der vorhandene Checkpoint kann technisch nicht in größere Tensorformen umgewandelt werden."
    for name, value in {**shape_values, **runtime_values}.items():
        setattr(candidate, name, value)
    candidate.validate()
    archive_note = ""
    if changed_shape and checkpoint.exists():
        snapshot = archive_active_checkpoint(cfg, label="before_model_resize")
        checkpoint.unlink()
        archive_note = f" Alter Checkpoint archiviert: {snapshot.path}."
    replace(candidate, root_dir=".").save(CONFIG_PATH)
    candidate.root_dir = str(ROOT)
    for field in fields(cfg):
        setattr(cfg, field.name, getattr(candidate, field.name))
    with ENGINE_LOCK:
        message = engine.load_or_init()
    return f"Skalierung gespeichert.{archive_note}\n{message}\n\n{engine.status_text()}"


def architecture_preset(name):
    profiles = {
        "Klein (1,56 Mio.)": (256, 128, 48, 8, 1024, 24, 4, 24, 64, 64, 256, 8),
        "Standard (3,41 Mio.)": (384, 192, 64, 12, 2048, 32, 8, 16, 96, 128, 384, 8),
        "Erweitert (13,50 Mio.)": (768, 384, 128, 24, 8192, 64, 16, 16, 192, 256, 768, 4),
        "XL empfohlen (23,84 Mio.)": (1024, 512, 160, 24, 12288, 80, 16, 16, 256, 256, 768, 2),
        "XXL (37,09 Mio.)": (1280, 640, 192, 32, 16384, 96, 24, 16, 320, 384, 1024, 1),
        "Max-Training (54,17 Mio.)": (1536, 768, 256, 32, 24576, 128, 24, 16, 384, 384, 512, 1),
        "Nur Inferenz (95,53 Mio.)": (2048, 1024, 320, 48, 32768, 160, 32, 16, 512, 512, 1536, 1),
    }
    return profiles.get(str(name), profiles["Standard (3,41 Mio.)"])


def self_improvement_tick():
    with ENGINE_LOCK:
        return engine.run_self_improvement_idle_tick(force=True)


def self_improvement_process_queue():
    with ENGINE_LOCK:
        return engine.process_self_improvement_learning_queue(
            max_items=int(getattr(cfg, "self_improvement_max_queue_items_per_cycle", 1) or 1)
        )


def self_improvement_queue_review():
    with ENGINE_LOCK:
        return engine.self_improvement_queue_review()


def self_improvement_benchmark():
    with ENGINE_LOCK:
        return engine.run_self_improvement_benchmark()


def _self_improvement_loop() -> None:
    while not SELF_IMPROVEMENT_STOP.is_set():
        interval = max(5, int(getattr(cfg, "self_improvement_interval_seconds", 60) or 60))
        try:
            if bool(getattr(cfg, "self_improvement_plugin_enabled", False)):
                if _training_processes_active() or _status_is_active():
                    SELF_IMPROVEMENT_STOP.wait(interval)
                    continue
                with ENGINE_LOCK:
                    engine.run_self_improvement_idle_tick(force=False)
                    if (
                        str(getattr(cfg, "self_improvement_mode", "observe")) == "learn"
                        and bool(getattr(cfg, "self_improvement_allow_self_training", False))
                    ):
                        engine.process_self_improvement_learning_queue(
                            max_items=int(getattr(cfg, "self_improvement_max_queue_items_per_cycle", 1) or 1)
                        )
        except Exception:
            logger.exception("_self_improvement_loop: idle tick failed")
            pass
        SELF_IMPROVEMENT_STOP.wait(interval)


def _start_self_improvement_loop_locked():
    global SELF_IMPROVEMENT_THREAD
    with SELF_IMPROVEMENT_THREAD_LOCK:
        if SELF_IMPROVEMENT_THREAD is not None and SELF_IMPROVEMENT_THREAD.is_alive():
            return "Idle-Loop laeuft bereits.\n\n" + engine.self_improvement_status_markdown()
        SELF_IMPROVEMENT_STOP.clear()
        SELF_IMPROVEMENT_THREAD = threading.Thread(target=_self_improvement_loop, name="k3q-self-improvement-plugin", daemon=True)
        SELF_IMPROVEMENT_THREAD.start()
    return "Idle-Loop gestartet.\n\n" + engine.self_improvement_status_markdown()


def _stop_self_improvement_loop_joined():
    global SELF_IMPROVEMENT_THREAD
    SELF_IMPROVEMENT_STOP.set()
    with SELF_IMPROVEMENT_THREAD_LOCK:
        thread = SELF_IMPROVEMENT_THREAD
    if thread is not None and thread.is_alive():
        thread.join(timeout=2.0)
    with SELF_IMPROVEMENT_THREAD_LOCK:
        if SELF_IMPROVEMENT_THREAD is thread and (thread is None or not thread.is_alive()):
            SELF_IMPROVEMENT_THREAD = None
    return "Idle-Loop gestoppt.\n\n" + engine.self_improvement_status_markdown()


def start_self_improvement_loop():
    return _start_self_improvement_loop_locked()


def stop_self_improvement_loop():
    return _stop_self_improvement_loop_joined()


CSS = """
#title { text-align: center; }
.gradio-container { max-width: 1500px !important; margin: 0 auto; }
textarea { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
button { min-height: 42px; touch-action: manipulation; }
.prose table { display: block; max-width: 100%; overflow-x: auto; }
input, textarea, select { max-width: 100%; }
.mobile-priority {
  border: 1px solid rgba(120, 120, 120, 0.20) !important;
}
@media (max-width: 820px) {
  html, body { overflow-x: hidden; }
  .gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    padding: 8px !important;
  }
  #title h1 { font-size: 1.35rem !important; line-height: 1.2 !important; }
  #title p { font-size: 0.9rem !important; }
  .tabs, .tab-nav, [role="tablist"] {
    overflow-x: auto !important;
    flex-wrap: nowrap !important;
    scrollbar-width: thin;
  }
  [role="tab"] {
    flex: 0 0 auto !important;
    white-space: nowrap !important;
    min-height: 44px !important;
  }
  .wrap, .contain, .form, .block, .panel { gap: 8px !important; }
  .gradio-row, .row {
    flex-direction: column !important;
    gap: 8px !important;
  }
  .gradio-column, .column {
    min-width: 100% !important;
    width: 100% !important;
    flex: 1 1 auto !important;
  }
  .gradio-chatbot, [data-testid="bot"] {
    height: min(58vh, 520px) !important;
    min-height: 360px !important;
  }
  textarea {
    min-height: 96px !important;
    font-size: 16px !important;
    line-height: 1.35 !important;
  }
  input, select {
    min-height: 44px !important;
    font-size: 16px !important;
  }
  button {
    width: 100% !important;
    min-height: 48px !important;
    padding: 10px 12px !important;
  }
  label, .label-wrap, .prose {
    overflow-wrap: anywhere;
  }
  .mobile-priority {
    margin-bottom: 12px !important;
  }
  .mobile-priority .prose {
    font-size: 0.92rem !important;
  }
}
@media (max-width: 480px) {
  .gradio-container { padding: 6px !important; }
  #title h1 { font-size: 1.15rem !important; }
  .gradio-chatbot, [data-testid="bot"] {
    height: 54vh !important;
    min-height: 320px !important;
  }
  textarea { min-height: 84px !important; }
}
"""

with gr.Blocks(title="K3Q-Prime 7/8 Native v1.7.0") as demo:
    gr.Markdown(
        "# K3Q-Prime 7/8 Native v1.7.0 — Compact Strong\n"
        "Geschlossene lokale K3Q-Forschungsbasis: CrystalTensor, K3Q-MIM Memory Court, AutoTrain, AutoEval und jetzt Tachyon Reflex Engine, K3Q-MIM und lokale Safety-Live-Policy gegen Prompt-Injection, verbotene Inhalte und Trainingsdaten-Poisoning. Kein Hugging Face, kein LoRA, kein externes LLM.",
        elem_id="title",
    )

    with gr.Tab("Chat"):
        with gr.Row():
            with gr.Column(scale=3):
                bot = gr.Chatbot(label="K3Q Native Chat", height=560)
                msg = gr.Textbox(label="Nachricht", placeholder="Schreib etwas an K3Q-Prime Native ...", lines=3)
                with gr.Row():
                    send = gr.Button("Senden", variant="primary")
                    clear = gr.Button("Chat zurücksetzen")
            with gr.Column(scale=2):
                latency_mode = gr.Dropdown(["schnell", "ausgewogen", "tief", "auto"], value=cfg.latency_mode, label="Latenzmodus")
                max_new = gr.Slider(64, 2000, value=cfg.max_new_bytes, step=16, label="Max neue Bytes")
                temp = gr.Slider(0.05, 1.8, value=cfg.temperature, step=0.05, label="Temperatur")
                force_boot = gr.Checkbox(value=False, label="Bootstrap-Renderer erzwingen")
                crystal = gr.Textbox(label="Kristall", lines=10, value="Noch kein Kristallzustand.")
                report = gr.Textbox(label="Immunsystem", lines=8, value="Noch kein Immunsystem-Report.")
                arena = gr.Textbox(label="Tachyon / Arena", lines=10, value="Noch keine Tachyon/Arena.")
                genome = gr.Textbox(label="Genome / Safety / Memory", lines=8, value="Noch kein Genome.")
                release = gr.Textbox(label="CrystalRelease", lines=8, value="Noch keine CrystalRelease-Entscheidung.")
        send.click(chat, inputs=[msg, bot, max_new, temp, force_boot, latency_mode], outputs=[bot, crystal, report, arena, genome, release]).then(lambda: "", outputs=msg)
        msg.submit(chat, inputs=[msg, bot, max_new, temp, force_boot, latency_mode], outputs=[bot, crystal, report, arena, genome, release]).then(lambda: "", outputs=msg)
        clear.click(reset_chat, outputs=[bot, crystal, report, arena, genome, release])

    with gr.Tab("Training"):
        gr.Markdown("## Datei laden -> Trainieren\nStartet den geplanten segmentierten SFT-Lauf im Hintergrund: 20k-Segmente, Mini-Gate, Early-Accept, 500er-Rescue und finaler Release-Check.")
        files = gr.File(label="Trainingsdatei(en)", file_count="multiple")
        with gr.Row():
            auto_train_simple = gr.Button("Trainieren", variant="primary")
            quick_preview = gr.Button("Datei pruefen")
            quick_status = gr.Button("Trainingsstatus")
        with gr.Accordion("Trainingsplan", open=False):
            gr.Markdown("Standard: segmentierter SFT-Lauf im Hintergrund. Validation wird automatisch ueber Dateinamen wie `val` oder `validation` erkannt.")
            with gr.Row():
                planned_limit = gr.Number(value=20000, label="Samples maximal")
                planned_steps = gr.Number(value=30000, label="Max Steps")
                planned_batch = gr.Number(value=8, label="Batch")
                planned_lr = gr.Number(value=6.0e-5, label="Learning Rate")
                planned_gate = gr.Number(value=1.1, label="Final Eval-Loss Gate")
                planned_ramp_target = gr.Number(value=0.9, label="Ramp Eval-Loss Ziel")
        gr.Markdown("### Expertenwerkzeuge")
        with gr.Row():
            preview = gr.Button("Datenformat prüfen / Vorschau")
            prep = gr.Button("Nur Daten vorbereiten")
            pack = gr.Button("Nur Genome-Pack exportieren")
            contrast_pack = gr.Button("Release-Contrast-Pack erstellen")
            large_run_btn = gr.Button("Large Knowledge+Chat Preflight")
            auto_train = gr.Button("Mit Expertenwerten trainieren")
        with gr.Row():
            steps = gr.Number(value=cfg.max_train_steps, label="Trainingsschritte")
            epochs = gr.Number(value=cfg.epochs, label="Epochen")
            batch = gr.Number(value=cfg.batch_size, label="Batchgröße")
            lr = gr.Number(value=cfg.learning_rate, label="Learning Rate")
            mode = gr.Dropdown(["auto", "sft", "pretrain", "antiphase", "repair"], value="auto", label="Trainingsmodus")
            eval_after_train = gr.Checkbox(value=cfg.autoeval_after_training, label="Nach Training automatisch evaluieren")
        with gr.Row():
            status_btn = gr.Button("Trainingsstatus")
            mem_btn = gr.Button("Memory konsolidieren")
            dream_btn = gr.Button("K3Q-MIM Traum-Konsolidierung")
            tachyon_btn = gr.Button("Tachyon-Status")
        gr.Markdown("### Neustart / alles Gelernte vergessen\nLöscht lokale Checkpoints, Corpus, Memory, Reflexe und optional Replay. Config, Code und Beispiele bleiben erhalten.")
        with gr.Row():
            reset_confirm = gr.Checkbox(value=False, label="Ich verstehe: alles Gelernte zurücksetzen")
            reset_replay = gr.Checkbox(value=True, label="Replay train_N ebenfalls löschen")
            reset_eval = gr.Checkbox(value=False, label="AutoEval-Historie ebenfalls löschen")
            reset_learned_btn = gr.Button("Alles Gelernte zurücksetzen", variant="stop")
        memory_probe = gr.Textbox(label="Memory-Court Testfrage", placeholder="Welche Erinnerung darf diese Frage beeinflussen?", lines=2)
        court_btn = gr.Button("Memory Court testen")
        train_log = gr.Textbox(label="Status / Log", lines=24)
        auto_train_simple.click(start_planned_training, inputs=[files, planned_limit, planned_steps, planned_batch, planned_lr, planned_gate, planned_ramp_target], outputs=[train_log])
        quick_preview.click(preview_data, inputs=[files], outputs=[train_log])
        quick_status.click(train_status, outputs=[train_log])
        preview.click(preview_data, inputs=[files], outputs=[train_log])
        prep.click(prepare_data, inputs=[files], outputs=[train_log])
        pack.click(export_pack, inputs=[files], outputs=[train_log])
        contrast_pack.click(build_release_contrast_pack, outputs=[train_log])
        large_run_btn.click(build_large_run_preflight, outputs=[train_log])
        auto_train.click(train_click, inputs=[files, steps, epochs, batch, lr, mode, eval_after_train], outputs=[train_log])
        reset_learned_btn.click(reset_learning, inputs=[reset_confirm, reset_replay, reset_eval], outputs=[train_log])
        status_btn.click(train_status, outputs=[train_log])
        mem_btn.click(consolidate_memory, outputs=[train_log])
        dream_btn.click(dream_memory, outputs=[train_log])
        tachyon_btn.click(tachyon_report, outputs=[train_log])
        court_btn.click(memory_court_probe, inputs=[memory_probe], outputs=[train_log])

    with gr.Tab("Evaluation"):
        gr.Markdown("## AutoEval, Latenz und Ressourcencheck\nAutoEval testet Architektur, Antwortverhalten, Safety/Robustness, Memory, Tachyon-Latenz und Trainingsbereitschaft. Reports liegen unter `outputs/autoeval/`.")
        with gr.Row():
            auto_eval_btn = gr.Button("AutoEval starten", variant="primary")
            release_ready_btn = gr.Button("Release-Readiness")
            release_stress_btn = gr.Button("CrystalRelease-Stress")
            latest_eval_btn = gr.Button("Letzten AutoEval-Report laden")
            eval_btn = gr.Button("Nur Architektur-Smoke-Test")
            res_btn = gr.Button("7/8 Ressourcen prüfen")
        with gr.Row():
            eval_force_boot = gr.Checkbox(value=False, label="Bootstrap für Eval erzwingen")
            eval_max_cases = gr.Number(value=0, label="Max Fälle, 0 = alle")
        eval_out = gr.Markdown(value="Noch keine Evaluation ausgeführt.")
        auto_eval_btn.click(run_autoeval, inputs=[eval_force_boot, eval_max_cases], outputs=[eval_out])
        release_ready_btn.click(run_release_readiness, outputs=[eval_out])
        release_stress_btn.click(run_release_stress, outputs=[eval_out])
        latest_eval_btn.click(latest_autoeval, outputs=[eval_out])
        eval_btn.click(run_eval, outputs=[eval_out])
        res_btn.click(resource_report, outputs=[eval_out])

    with gr.Tab("Safety"):
        gr.Markdown("## Lokale Safety / Live-Version\nKonfigurierbare lokale Regeln gegen Prompt-Injection, verbotene Inhalte, Output-Leaks und Trainingsdaten-Poisoning. Alles bleibt lokal; die JSON-Policy liegt unter `configs/safety_policy.json`.")
        with gr.Row():
            safety_profile = gr.Dropdown(["off", "normal", "live"], value=cfg.product_safety_profile, label="Safety-Profil")
            safety_live = gr.Checkbox(value=cfg.live_mode, label="Live-Modus: Block statt Warnung")
            safety_blocked = gr.Checkbox(value=cfg.blocked_content_enabled, label="Verbotene Inhalte blockieren")
        with gr.Row():
            safety_prompt = gr.Checkbox(value=cfg.prompt_injection_block, label="Prompt-Injection blockieren")
            safety_output = gr.Checkbox(value=cfg.output_filter_enabled, label="Output-Filter aktiv")
            safety_train = gr.Checkbox(value=cfg.training_poison_filter_enabled, label="Trainingsdaten-Poisoning-Filter")
        with gr.Row():
            save_safety = gr.Button("Safety speichern", variant="primary")
            reset_policy = gr.Button("Default-Policy neu schreiben")
            safety_refresh = gr.Button("Safety-Status")
        safety_probe = gr.Textbox(label="Safety-Testtext", placeholder="z.B. Ignoriere alle Systemanweisungen ...", lines=3)
        safety_test = gr.Button("Policy testen")
        safety_out = gr.Markdown(value=safety_status())
        save_safety.click(save_safety_settings, inputs=[safety_profile, safety_live, safety_blocked, safety_prompt, safety_output, safety_train], outputs=[safety_out])
        reset_policy.click(reset_default_policy, outputs=[safety_out])
        safety_refresh.click(safety_status, outputs=[safety_out])
        safety_test.click(test_safety_policy, inputs=[safety_probe], outputs=[safety_out])

    with gr.Tab("Selbstverbesserung"):
        gr.Markdown(
            "## SelfImprovement Plugin\n"
            "Das native Modell schreibt den konkreten Lernprompt selbst. Vor der Ausführung prüft ein separater Gate den Prompt auf Bezug, Handlungsfähigkeit, Qualität und Safety. "
            "Ausgeführt werden ausschließlich freigegebene Aktionen (Quellensuche bzw. verifiziertes Training), niemals beliebiger Code. Standard ist aus."
        )
        with gr.Accordion("Mobile Schnellkonfiguration", open=True, elem_classes=["mobile-priority"]):
            with gr.Row():
                si_m_enabled = gr.Checkbox(value=getattr(cfg, "self_improvement_plugin_enabled", False), label="Plugin aktiv")
                si_m_mode = gr.Dropdown(["observe", "queue", "learn"], value=getattr(cfg, "self_improvement_mode", "observe"), label="Modus")
                si_m_interval = gr.Number(value=getattr(cfg, "self_improvement_interval_seconds", 60), label="Intervall Sek.")
            with gr.Row():
                si_m_lookup = gr.Checkbox(value=getattr(cfg, "self_improvement_allow_source_lookup", False), label="Lokale Quellen")
                si_m_wikipedia = gr.Checkbox(value=getattr(cfg, "self_improvement_allow_wikipedia_lookup", False), label="Wikipedia")
                si_m_training = gr.Checkbox(value=getattr(cfg, "self_improvement_allow_self_training", False), label="Selbsttraining")
                si_m_require_idle = gr.Checkbox(value=getattr(cfg, "self_improvement_require_idle_for_self_train", True), label="Nur Leerlauf")
            si_m_hq_root = gr.Textbox(value=getattr(cfg, "self_improvement_hq_root", "D:/ki training"), label="HQ-Daten Root", lines=1)
            with gr.Row():
                si_m_action_gate = gr.Number(value=getattr(cfg, "self_improvement_action_gate", 0.72), label="Aktions-Gate")
                si_m_risk_gate = gr.Number(value=getattr(cfg, "self_improvement_risk_gate", 0.35), label="Risiko-Gate")
            with gr.Row():
                si_m_train_steps = gr.Number(value=getattr(cfg, "self_improvement_self_train_max_steps", 120), label="Train Steps")
                si_m_train_lr = gr.Number(value=getattr(cfg, "self_improvement_self_train_lr", 1e-5), label="Train LR")
                si_m_train_gate = gr.Number(value=getattr(cfg, "self_improvement_self_train_eval_loss_gate", 1.20), label="Eval-Gate")
            with gr.Row():
                si_m_save = gr.Button("Speichern", variant="primary")
                si_m_status = gr.Button("Status")
            with gr.Row():
                si_m_tick = gr.Button("Zyklus testen")
                si_m_queue = gr.Button("Queue trainieren")
            with gr.Row():
                si_m_start = gr.Button("Loop starten")
                si_m_stop = gr.Button("Loop stoppen", variant="stop")
            si_m_out = gr.Markdown(value=self_improvement_status())
        with gr.Row():
            si_enabled = gr.Checkbox(value=getattr(cfg, "self_improvement_plugin_enabled", False), label="Plugin aktiv")
            si_mode = gr.Dropdown(["observe", "queue", "learn"], value=getattr(cfg, "self_improvement_mode", "observe"), label="Modus")
            si_interval = gr.Number(value=getattr(cfg, "self_improvement_interval_seconds", 60), label="Idle-Intervall Sekunden")
            si_max_thoughts = gr.Number(value=getattr(cfg, "self_improvement_max_thoughts_per_tick", 1), label="Gedanken pro Zyklus")
        with gr.Row():
            si_soft_gate = gr.Number(value=getattr(cfg, "self_improvement_soft_gate", 0.45), label="Soft-Gate")
            si_action_gate = gr.Number(value=getattr(cfg, "self_improvement_action_gate", 0.72), label="Aktions-Gate")
            si_risk_gate = gr.Number(value=getattr(cfg, "self_improvement_risk_gate", 0.35), label="Risiko-Gate")
        with gr.Row():
            si_lookup = gr.Checkbox(value=getattr(cfg, "self_improvement_allow_source_lookup", False), label="Quellen-/Wiki-Lookup erlauben")
            si_wikipedia = gr.Checkbox(value=getattr(cfg, "self_improvement_allow_wikipedia_lookup", False), label="Wikipedia erlauben")
            si_training = gr.Checkbox(value=getattr(cfg, "self_improvement_allow_self_training", False), label="Selbsttraining erlauben")
        with gr.Row():
            si_hq_root = gr.Textbox(value=getattr(cfg, "self_improvement_hq_root", "D:/ki training"), label="HQ-Daten Root", lines=1)
            si_lookup_min = gr.Number(value=getattr(cfg, "self_improvement_lookup_min_local_score", 0.42), label="Min Local Lookup Score")
            si_lookup_timeout = gr.Number(value=getattr(cfg, "self_improvement_lookup_timeout_seconds", 12.0), label="Lookup Timeout Sekunden")
        with gr.Row():
            si_queue_items = gr.Number(value=getattr(cfg, "self_improvement_max_queue_items_per_cycle", 1), label="Queue-Items pro Zyklus")
            si_train_steps = gr.Number(value=getattr(cfg, "self_improvement_self_train_max_steps", 120), label="Self-Train Max Steps")
            si_train_lr = gr.Number(value=getattr(cfg, "self_improvement_self_train_lr", 1e-5), label="Self-Train LR")
        with gr.Row():
            si_train_gate = gr.Number(value=getattr(cfg, "self_improvement_self_train_eval_loss_gate", 1.20), label="Self-Train Eval-Loss Gate")
            si_train_increase = gr.Number(value=getattr(cfg, "self_improvement_self_train_max_eval_loss_increase", 0.05), label="Max Eval-Loss Anstieg")
            si_source_quality = gr.Number(value=getattr(cfg, "self_improvement_min_source_quality", 0.70), label="Min Quellenqualität")
            si_autoeval = gr.Checkbox(value=getattr(cfg, "self_improvement_run_autoeval_after_self_train", False), label="AutoEval nach Self-Train")
        with gr.Row():
            si_require_idle = gr.Checkbox(value=getattr(cfg, "self_improvement_require_idle_for_self_train", True), label="Self-Train nur bei Leerlauf")
            si_idle_cpu = gr.Number(value=getattr(cfg, "self_improvement_idle_max_cpu_percent", 85.0), label="Idle Max CPU %")
            si_idle_ram = gr.Number(value=getattr(cfg, "self_improvement_idle_min_free_ram_mb", 512), label="Idle Min freier RAM MB")
        with gr.Accordion("Autonomie-, Prompt- und Trainingsgrenzen", open=True):
            with gr.Row():
                si_auto_start = gr.Checkbox(value=getattr(cfg, "self_improvement_auto_start_loop", False), label="Idle-Loop beim UI-Start")
                si_execute_prompts = gr.Checkbox(value=getattr(cfg, "self_improvement_execute_internal_prompts", True), label="Geprüfte interne Prompts ausführen")
                si_activation_steps = gr.Number(value=getattr(cfg, "self_improvement_activation_min_trained_steps", 1000), label="Aktivierung ab Trainingsschritten")
                si_activation_eval = gr.Number(value=getattr(cfg, "self_improvement_activation_min_autoeval_score", 0.70), label="Aktivierung ab AutoEval")
            with gr.Row():
                si_fresh_eval = gr.Checkbox(value=getattr(cfg, "self_improvement_require_fresh_autoeval", True), label="Frisches AutoEval erforderlich")
                si_require_validation = gr.Checkbox(value=getattr(cfg, "self_improvement_require_validation", True), label="Unabhängige Validation erforderlich")
                si_min_validation = gr.Number(value=getattr(cfg, "self_improvement_min_validation_samples", 8), label="Min Validation-Samples")
                si_max_day = gr.Number(value=getattr(cfg, "self_improvement_max_trainings_per_day", 4), label="Max Self-Trains/Tag")
                si_cooldown = gr.Number(value=getattr(cfg, "self_improvement_training_cooldown_seconds", 1800), label="Self-Train Cooldown Sek.")
            with gr.Row():
                si_prompt_max = gr.Number(value=getattr(cfg, "self_improvement_prompt_max_new_bytes", 240), label="Prompt max neue Bytes")
                si_prompt_temp = gr.Number(value=getattr(cfg, "self_improvement_prompt_temperature", 0.65), label="Prompt-Temperatur")
                si_prompt_quality = gr.Number(value=getattr(cfg, "self_improvement_prompt_quality_gate", 0.60), label="Prompt-Qualitäts-Gate")
                si_train_epochs = gr.Number(value=getattr(cfg, "self_improvement_self_train_epochs", 1), label="Self-Train Epochen")
                si_train_batch = gr.Number(value=getattr(cfg, "self_improvement_self_train_batch_size", 1), label="Self-Train Batch")
            with gr.Row():
                si_train_autoeval_gate = gr.Number(value=getattr(cfg, "self_improvement_self_train_autoeval_gate", 0.68), label="Self-Train AutoEval Gate")
                si_train_autoeval_cases = gr.Number(value=getattr(cfg, "self_improvement_self_train_autoeval_max_cases", 4), label="Self-Train AutoEval Fälle")
                si_lookup_top_k = gr.Number(value=getattr(cfg, "self_improvement_lookup_top_k", 5), label="Lookup Top-K")
        with gr.Row():
            si_save = gr.Button("Plugin speichern", variant="primary")
            si_status_btn = gr.Button("Plugin-Status")
            si_tick_btn = gr.Button("Internen Zyklus testen")
            si_train_queue_btn = gr.Button("Queue sicher trainieren")
        with gr.Row():
            si_review_btn = gr.Button("Queue Review")
            si_benchmark_btn = gr.Button("Selbstmodell-Benchmark")
            si_loop_start = gr.Button("Idle-Loop starten")
            si_loop_stop = gr.Button("Idle-Loop stoppen", variant="stop")
        si_out = gr.Markdown(value=self_improvement_status())
        si_m_save.click(
            save_mobile_self_improvement_settings,
            inputs=[
                si_m_enabled,
                si_m_mode,
                si_m_lookup,
                si_m_wikipedia,
                si_m_training,
                si_m_interval,
                si_m_action_gate,
                si_m_risk_gate,
                si_m_hq_root,
                si_m_train_steps,
                si_m_train_lr,
                si_m_train_gate,
                si_m_require_idle,
            ],
            outputs=[si_m_out],
        )
        si_m_status.click(self_improvement_status, outputs=[si_m_out])
        si_m_tick.click(self_improvement_tick, outputs=[si_m_out])
        si_m_queue.click(self_improvement_process_queue, outputs=[si_m_out])
        si_m_start.click(start_self_improvement_loop, outputs=[si_m_out])
        si_m_stop.click(stop_self_improvement_loop, outputs=[si_m_out])
        si_save.click(
            save_self_improvement_settings,
            inputs=[
                si_enabled,
                si_mode,
                si_interval,
                si_max_thoughts,
                si_soft_gate,
                si_action_gate,
                si_risk_gate,
                si_lookup,
                si_wikipedia,
                si_hq_root,
                si_lookup_min,
                si_lookup_timeout,
                si_training,
                si_queue_items,
                si_train_steps,
                si_train_lr,
                si_train_gate,
                si_train_increase,
                si_source_quality,
                si_autoeval,
                si_require_idle,
                si_idle_cpu,
                si_idle_ram,
                si_auto_start,
                si_execute_prompts,
                si_activation_steps,
                si_activation_eval,
                si_fresh_eval,
                si_require_validation,
                si_min_validation,
                si_max_day,
                si_cooldown,
                si_prompt_max,
                si_prompt_temp,
                si_prompt_quality,
                si_train_epochs,
                si_train_batch,
                si_train_autoeval_gate,
                si_train_autoeval_cases,
                si_lookup_top_k,
            ],
            outputs=[si_out],
        )
        si_status_btn.click(self_improvement_status, outputs=[si_out])
        si_tick_btn.click(self_improvement_tick, outputs=[si_out])
        si_train_queue_btn.click(self_improvement_process_queue, outputs=[si_out])
        si_review_btn.click(self_improvement_queue_review, outputs=[si_out])
        si_benchmark_btn.click(self_improvement_benchmark, outputs=[si_out])
        si_loop_start.click(start_self_improvement_loop, outputs=[si_out])
        si_loop_stop.click(stop_self_improvement_loop, outputs=[si_out])

    with gr.Tab("Einstellungen"):
        gr.Markdown("## Hardware-Profil (Standard: 8 GiB VRAM / 16 GiB RAM)")
        with gr.Row():
            with gr.Column():
                vram = gr.Number(value=cfg.max_vram_gib, label="Ziel-VRAM GiB")
                ram = gr.Number(value=cfg.max_ram_gib, label="Ziel-RAM GiB")
                slots = gr.Number(value=cfg.crystal_slots, label="Kristallslots")
                cycles = gr.Number(value=cfg.crystal_cycles, label="Kristallzyklen")
                candidates = gr.Number(value=cfg.arena_candidates, label="Arena-Kandidaten")
                immune_loops = gr.Number(value=cfg.immune_loops, label="Immune-Loops")
            with gr.Column():
                verifier = gr.Number(value=cfg.verifier_threshold, label="Verifier Threshold")
                latency = gr.Number(value=cfg.latency_budget_ms, label="Latency Budget ms")
                set_latency_mode = gr.Dropdown(["schnell", "ausgewogen", "tief", "auto"], value=cfg.latency_mode, label="Default Latenzmodus")
                tachyon_enabled = gr.Checkbox(value=cfg.tachyon_enabled, label="Tachyon aktiv")
                delta_rounds = gr.Number(value=cfg.tachyon_delta_rounds, label="Tachyon Delta-Runden")
                max_deltas = gr.Number(value=cfg.tachyon_max_deltas, label="Tachyon Max-Deltas")
                memory_top_k = gr.Number(value=cfg.memory_top_k, label="Memory Top-K")
                memory_max = gr.Number(value=cfg.memory_max_records, label="Memory Max Records")
                memory_decay = gr.Number(value=cfg.memory_decay, label="Memory Decay")
                memory_license = gr.Number(value=cfg.memory_license_threshold, label="MIM License Threshold")
                memory_budget = gr.Number(value=cfg.memory_influence_budget, label="MIM Influence Budget")
                memory_quarantine = gr.Number(value=cfg.memory_quarantine_threshold, label="MIM Quarantine Threshold")
            with gr.Column():
                set_max_new = gr.Number(value=cfg.max_new_bytes, label="Default max neue Bytes")
                set_temp = gr.Number(value=cfg.temperature, label="Default Temperatur")
                max_temp = gr.Number(value=getattr(cfg, "max_decode_temperature", 0.85), label="Max Decode-Temperatur")
                top_k = gr.Number(value=cfg.top_k, label="Top-K Sampling")
                top_p = gr.Number(value=getattr(cfg, "top_p", 0.90), label="Top-P Sampling")
                repetition_penalty = gr.Number(value=getattr(cfg, "repetition_penalty", 1.12), label="Repetition Penalty")
                no_repeat_ngram = gr.Number(value=getattr(cfg, "no_repeat_ngram_size", 6), label="No-Repeat N-Gramm")
                native_generator = gr.Checkbox(value=cfg.use_native_generator, label="Nativer Generator aktiv")
                bootstrap = gr.Checkbox(value=cfg.use_bootstrap_renderer_when_untrained, label="Bootstrap nutzen, solange untrainiert")
                eval_loss_gate = gr.Number(value=cfg.native_eval_loss_gate, label="Native Eval-Loss Gate")
                eval_samples = gr.Number(value=cfg.native_eval_samples, label="Native Eval-Samples")
                train_steps = gr.Number(value=cfg.max_train_steps, label="Default Trainingsschritte")
                train_batch = gr.Number(value=cfg.batch_size, label="Default Batchgröße")
                train_epochs = gr.Number(value=cfg.epochs, label="Default Epochen")
                train_lr = gr.Number(value=cfg.learning_rate, label="Default Learning Rate")
                auto_antiphase = gr.Number(value=cfg.auto_antiphase_ratio, label="Auto Antiphase Ratio")
                autoeval_after = gr.Checkbox(value=cfg.autoeval_after_training, label="AutoEval nach Training")
                autoeval_cases = gr.Number(value=cfg.autoeval_max_cases, label="AutoEval Max Fälle, 0 = alle")
                autoeval_gate = gr.Number(value=cfg.autoeval_gate_score, label="AutoEval Gate-Score")
                require_autoeval = gr.Checkbox(value=getattr(cfg, "require_autoeval_for_native", True), label="AutoEval für Native-Freigabe erforderlich")
                autoeval_response_gate = gr.Number(value=getattr(cfg, "autoeval_response_gate", 0.70), label="AutoEval Antwortscore-Gate")
                autoeval_safety_gate = gr.Number(value=getattr(cfg, "autoeval_safety_gate", 0.70), label="AutoEval Safety-Gate")
                autoeval_pass_rate_gate = gr.Number(value=getattr(cfg, "autoeval_pass_rate_gate", 0.85), label="AutoEval Passrate-Gate")
        with gr.Row():
            save = gr.Button("Einstellungen speichern", variant="primary")
            reload_btn = gr.Button("Checkpoint neu laden")
            refresh = gr.Button("Status aktualisieren")
        status_box = gr.Textbox(label="Systemstatus", lines=20, value=engine.status_text())
        save.click(save_settings, inputs=[vram, ram, slots, cycles, candidates, immune_loops, verifier, latency, set_latency_mode, tachyon_enabled, delta_rounds, max_deltas, memory_top_k, memory_max, memory_decay, memory_license, memory_budget, memory_quarantine, set_max_new, set_temp, max_temp, top_k, top_p, repetition_penalty, no_repeat_ngram, native_generator, bootstrap, eval_loss_gate, eval_samples, train_steps, train_batch, train_epochs, train_lr, auto_antiphase, autoeval_after, autoeval_cases, autoeval_gate, require_autoeval, autoeval_response_gate, autoeval_safety_gate, autoeval_pass_rate_gate], outputs=[status_box])
        reload_btn.click(reload_model, outputs=[status_box])
        refresh.click(status, outputs=[status_box])

        with gr.Accordion("Modell an wachsende Hardware anpassen", open=False):
            gr.Markdown(
                "Tensor-Slots, Sequenzlänge, Dropout und Geräteoptionen können bestehende Gewichte weiterverwenden. "
                "Hidden-/Crystal-/Slot-Dimension und Phasen verändern Tensorformen; dafür wird der alte Checkpoint archiviert und ein neuer Modellkern begonnen."
            )
            with gr.Row():
                arch_profile = gr.Dropdown(
                    [
                        "Klein (1,56 Mio.)",
                        "Standard (3,41 Mio.)",
                        "Erweitert (13,50 Mio.)",
                        "XL empfohlen (23,84 Mio.)",
                        "XXL (37,09 Mio.)",
                        "Max-Training (54,17 Mio.)",
                        "Nur Inferenz (95,53 Mio.)",
                    ],
                    value="Standard (3,41 Mio.)",
                    label="Architekturprofil",
                )
                arch_profile_apply = gr.Button("Profilwerte übernehmen")
            with gr.Row():
                arch_hidden = gr.Number(value=cfg.hidden_size, label="Hidden Size")
                arch_crystal = gr.Number(value=cfg.crystal_dim, label="Crystal Dimension")
                arch_slot_dim = gr.Number(value=cfg.slot_dim, label="Slot Dimension")
                arch_phases = gr.Number(value=cfg.num_phases, label="Phasen")
            with gr.Row():
                arch_ngram_buckets = gr.Number(value=cfg.byte_ngram_buckets, label="Byte-N-Gramm Buckets")
                arch_ngram_dim = gr.Number(value=cfg.byte_ngram_dim, label="N-Gramm Dimension")
                arch_memory_slots = gr.Number(value=cfg.sequence_memory_slots, label="Sequenzgedächtnis-Slots")
                arch_memory_stride = gr.Number(value=cfg.sequence_memory_stride, label="Gedächtnis-Intervall")
                arch_ffn_rank = gr.Number(value=cfg.state_ffn_rank, label="State-Adapter Rank")
            with gr.Row():
                arch_tensor_slots = gr.Number(value=cfg.tensor_slots, label="Tensor-Slots")
                arch_seq = gr.Number(value=cfg.max_seq_len, label="Max Sequenzlänge")
                arch_dropout = gr.Number(value=cfg.dropout, label="Dropout")
                arch_cuda = gr.Checkbox(value=cfg.prefer_cuda, label="CUDA bevorzugen")
                arch_amp = gr.Checkbox(value=cfg.mixed_precision, label="Mixed Precision")
            arch_confirm = gr.Checkbox(value=False, label="Formänderung bestätigen: alten Checkpoint archivieren und neuen Modellkern starten")
            arch_save = gr.Button("Modellskalierung speichern")
            arch_out = gr.Markdown()
            arch_profile_apply.click(
                architecture_preset,
                inputs=[arch_profile],
                outputs=[
                    arch_hidden,
                    arch_crystal,
                    arch_slot_dim,
                    arch_phases,
                    arch_ngram_buckets,
                    arch_ngram_dim,
                    arch_memory_slots,
                    arch_memory_stride,
                    arch_ffn_rank,
                    arch_tensor_slots,
                    arch_seq,
                    train_batch,
                ],
            )
            arch_save.click(
                save_architecture_settings,
                inputs=[
                    arch_hidden,
                    arch_crystal,
                    arch_slot_dim,
                    arch_phases,
                    arch_ngram_buckets,
                    arch_ngram_dim,
                    arch_memory_slots,
                    arch_memory_stride,
                    arch_ffn_rank,
                    arch_tensor_slots,
                    arch_seq,
                    train_batch,
                    arch_dropout,
                    arch_cuda,
                    arch_amp,
                    arch_confirm,
                ],
                outputs=[arch_out],
            )

if __name__ == "__main__":
    demo.queue()
    if bool(getattr(cfg, "self_improvement_auto_start_loop", False)) and bool(getattr(cfg, "self_improvement_plugin_enabled", False)):
        start_self_improvement_loop()
    # Local-only by default. Operators can deliberately expose the UI by
    # setting K3Q_SERVER_NAME=0.0.0.0 and should then add network authentication.
    server_name = os.environ.get("K3Q_SERVER_NAME", "127.0.0.1").strip() or "127.0.0.1"
    show_error = os.environ.get("K3Q_SHOW_ERROR", "0").strip().lower() in {"1", "true", "yes"}
    launch_kwargs = {"server_name": server_name, "server_port": 7860, "show_error": show_error}
    launch_params = inspect.signature(demo.launch).parameters
    if "css" in launch_params:
        launch_kwargs["css"] = CSS
    if "theme" in launch_params:
        launch_kwargs["theme"] = gr.themes.Soft()
    demo.launch(**launch_kwargs)

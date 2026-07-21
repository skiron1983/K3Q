from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


AdaptiveAction = Literal["continue", "success_stop", "max_steps_stop", "reduce_lr", "rollback", "plateau_stop"]


@dataclass(frozen=True)
class AdaptiveThresholds:
    max_new_steps: int
    success_patience: int = 3
    plateau_patience: int = 3
    regression_patience: int = 2
    target_train_loss: float = 0.0
    target_eval_loss: float = 0.0
    target_gate_score: float = 1.0
    min_eval_delta: float = 0.005
    max_eval_regression: float = 0.08
    lr_reduce_factor: float = 0.5
    min_lr: float = 1.0e-6
    require_gate_pass: bool = True


@dataclass(frozen=True)
class AdaptiveObservation:
    chunk: int
    trained_steps: int
    new_steps: int
    train_loss: float
    eval_loss: float
    gate_score: float
    gate_passed: bool
    learning_rate: float
    reasons: list[str]
    train_seconds: float = 0.0
    gate_seconds: float = 0.0
    steps_per_second: float = 0.0
    samples_per_second: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AdaptiveDecision:
    action: AdaptiveAction
    reason: str
    success_streak: int
    plateau_streak: int
    regression_streak: int
    best_eval_loss: float
    next_learning_rate: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finite(value: float, fallback: float = 0.0) -> float:
    try:
        result = float(value)
    except Exception:
        return fallback
    if result != result or result in {float("inf"), float("-inf")}:
        return fallback
    return result


def observation_meets_success(obs: AdaptiveObservation, thresholds: AdaptiveThresholds) -> bool:
    train_ok = thresholds.target_train_loss <= 0.0 or _finite(obs.train_loss, 1e9) <= thresholds.target_train_loss
    eval_ok = thresholds.target_eval_loss <= 0.0 or _finite(obs.eval_loss, 1e9) <= thresholds.target_eval_loss
    score_ok = _finite(obs.gate_score) >= thresholds.target_gate_score
    gate_ok = bool(obs.gate_passed) if thresholds.require_gate_pass else score_ok
    return bool(train_ok and eval_ok and score_ok and gate_ok)


def _success_streak(history: list[AdaptiveObservation], thresholds: AdaptiveThresholds) -> int:
    streak = 0
    for obs in reversed(history):
        if observation_meets_success(obs, thresholds):
            streak += 1
        else:
            break
    return streak


def _plateau_streak(history: list[AdaptiveObservation], thresholds: AdaptiveThresholds) -> int:
    best = float("inf")
    streak = 0
    for obs in history:
        loss = _finite(obs.eval_loss, float("inf"))
        if loss < best - max(0.0, thresholds.min_eval_delta):
            best = loss
            streak = 0
        else:
            streak += 1
    return streak


def _regression_streak(history: list[AdaptiveObservation], thresholds: AdaptiveThresholds) -> int:
    best = float("inf")
    flags: list[bool] = []
    for obs in history:
        loss = _finite(obs.eval_loss, float("inf"))
        flags.append(best < float("inf") and loss > best + max(0.0, thresholds.max_eval_regression))
        if loss < best:
            best = loss
    streak = 0
    for flag in reversed(flags):
        if flag:
            streak += 1
        else:
            break
    return streak


def decide_adaptive_action(
    history: list[AdaptiveObservation],
    thresholds: AdaptiveThresholds,
    *,
    current_lr: float,
) -> AdaptiveDecision:
    if not history:
        return AdaptiveDecision("continue", "Noch keine Messung vorhanden.", 0, 0, 0, float("inf"), current_lr)

    best_eval = min(_finite(obs.eval_loss, float("inf")) for obs in history)
    success = _success_streak(history, thresholds)
    plateau = _plateau_streak(history, thresholds)
    regression = _regression_streak(history, thresholds)
    latest = history[-1]
    next_lr = max(thresholds.min_lr, current_lr * thresholds.lr_reduce_factor)

    if success >= max(1, thresholds.success_patience):
        return AdaptiveDecision(
            "success_stop",
            f"Erfolg: {success} Messungen in Folge unter/ueber den Ziel-Gates.",
            success,
            plateau,
            regression,
            best_eval,
            current_lr,
        )

    if latest.new_steps >= thresholds.max_new_steps:
        return AdaptiveDecision(
            "max_steps_stop",
            f"Maximale neue Schritte erreicht: {latest.new_steps}/{thresholds.max_new_steps}.",
            success,
            plateau,
            regression,
            best_eval,
            current_lr,
        )

    if regression >= max(1, thresholds.regression_patience):
        return AdaptiveDecision(
            "rollback",
            f"Regression: Eval-Loss {regression} Messungen in Folge deutlich schlechter als der beste Stand.",
            success,
            plateau,
            regression,
            best_eval,
            current_lr,
        )

    if plateau >= max(1, thresholds.plateau_patience):
        if current_lr <= thresholds.min_lr * 1.001:
            return AdaptiveDecision(
                "plateau_stop",
                "Plateau erreicht und Learning Rate ist bereits am Minimum.",
                success,
                plateau,
                regression,
                best_eval,
                current_lr,
            )
        return AdaptiveDecision(
            "reduce_lr",
            f"Plateau: {plateau} Messungen ohne ausreichende Eval-Verbesserung; Learning Rate senken.",
            success,
            plateau,
            regression,
            best_eval,
            next_lr,
        )

    return AdaptiveDecision(
        "continue",
        "Weitertrainieren: Erfolgsgate noch nicht stabil genug, keine harte Regression.",
        success,
        plateau,
        regression,
        best_eval,
        current_lr,
    )

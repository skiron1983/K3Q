from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import json

from .atomic_io import atomic_write_text


@dataclass
class K3QNativeConfig:
    project_name: str = "K3Q-Prime 7/8 Native v1.7.0 - Compact Strong"
    version: str = "1.7.0-compact-strong"

    # Default design target; both limits remain configurable in the UI.
    max_vram_gib: int = 8
    max_ram_gib: int = 16
    prefer_cuda: bool = True
    mixed_precision: bool = True
    accelerator_tensor_pipeline: bool = True
    memory_search_on_accelerator: bool = True
    enforce_no_external_llm: bool = True

    # Native closed model. No HF / Transformers / LoRA / PEFT.
    vocab_size: int = 260
    hidden_size: int = 384
    crystal_dim: int = 192
    slot_dim: int = 64
    tensor_slots: int = 128
    num_phases: int = 12
    max_seq_len: int = 384
    dropout: float = 0.05
    # Compact-capacity extensions: byte n-gram lexical features, a sparse
    # recurrent context bank and a low-rank nonlinear state adapter.
    byte_ngram_buckets: int = 2048
    byte_ngram_dim: int = 32
    crystal_text_dim: int = 96
    crystal_text_bytes: int = 96
    sequence_memory_slots: int = 8
    sequence_memory_stride: int = 16
    state_ffn_rank: int = 96

    # Inference. Crystal interface remains tensor-only; visible prompt is ordinary chat text.
    max_new_bytes: int = 420
    temperature: float = 0.55
    max_decode_temperature: float = 0.85
    top_k: int = 32
    top_p: float = 0.90
    repetition_penalty: float = 1.12
    no_repeat_ngram_size: int = 6
    prompt_anchor_min_mix: float = 0.24
    use_native_generator: bool = True
    require_prompt_binding_for_native_chat: bool = True
    native_release_decoder_enabled: bool = True
    native_release_binding_threshold: float = 0.62
    chat_control_enabled: bool = True
    chat_control_policy_path: str = "configs/chat_control_policy.json"
    use_bootstrap_renderer_when_untrained: bool = True
    native_eval_loss_gate: float = 2.20
    native_eval_samples: int = 64

    # Frontier scaffold: no external experts, but richer internal passes.
    arena_candidates: int = 7
    arena_cycles: int = 2
    immune_loops: int = 2
    verifier_threshold: float = 0.48
    latency_budget_ms: int = 2500
    frontier_mode: bool = True
    safety_strictness: float = 0.62

    # v1.4 local product-safety layer. Purely local; no cloud moderation.
    # profile: off | normal | live. Live blocks configured forbidden content and prompt-injection attempts.
    product_safety_profile: str = "normal"
    live_mode: bool = False
    safety_policy_path: str = "configs/safety_policy.json"
    blocked_content_enabled: bool = True
    prompt_injection_block: bool = True
    output_filter_enabled: bool = True
    training_poison_filter_enabled: bool = True
    training_quarantine_path: str = "data/quarantine/training_quarantine.jsonl"

    # Crystal engine
    crystal_slots: int = 2048
    crystal_cycles: int = 8
    training_crystal_slots: int = 128
    training_crystal_cycles: int = 2
    training_max_seq_len: int = 256
    training_eval_samples: int = 32
    training_num_workers: int = -1  # -1 = auto for accelerator training
    training_eval_num_workers: int = -1
    training_eval_batch_size: int = 16
    training_target_effective_batch_size: int = 32
    training_item_cache_size: int = 512
    memory_top_k: int = 5
    memory_max_records: int = 20000
    memory_decay: float = 0.0025
    memory_min_keep_score: float = 0.05
    memory_license_threshold: float = 0.10
    memory_influence_budget: float = 0.32
    memory_quarantine_threshold: float = 0.74
    memory_dream_target_ratio: float = 0.55


    # K3Q-Tachyon: latency-aware event-driven reasoning.
    tachyon_enabled: bool = True
    latency_mode: str = "auto"  # schnell | ausgewogen | tief | auto
    tachyon_delta_rounds: int = 4
    tachyon_max_deltas: int = 48
    reflex_store_path: str = "data/k3q_reflexes.jsonl"
    reflex_max_records: int = 2048
    proof_cache_path: str = "data/k3q_proof_cache.jsonl"
    proof_cache_max_records: int = 4096
    stability_threshold: float = 0.82

    # Optional plugin: internal thought evolution for self-improvement.
    # Disabled by default so experiments cannot destabilize the native core.
    self_improvement_plugin_enabled: bool = False
    self_improvement_mode: str = "observe"  # observe | queue | learn
    self_improvement_interval_seconds: int = 60
    self_improvement_max_thoughts_per_tick: int = 1
    self_improvement_soft_gate: float = 0.45
    self_improvement_action_gate: float = 0.72
    self_improvement_risk_gate: float = 0.35
    self_improvement_allow_source_lookup: bool = False
    self_improvement_allow_wikipedia_lookup: bool = False
    self_improvement_hq_root: str = "D:/ki training"
    self_improvement_lookup_min_local_score: float = 0.42
    self_improvement_lookup_timeout_seconds: float = 12.0
    self_improvement_lookup_top_k: int = 5
    self_improvement_allow_self_training: bool = False
    self_improvement_store_path: str = "data/plugins/self_improvement/thoughts.jsonl"
    self_improvement_state_path: str = "data/plugins/self_improvement/state.json"
    self_improvement_queue_path: str = "data/plugins/self_improvement/learning_queue.jsonl"
    self_improvement_verified_queue_path: str = "data/wiki_missing_knowledge_candidates.jsonl"
    self_improvement_lookup_history_path: str = "data/plugins/self_improvement/source_lookup_history.jsonl"
    self_improvement_reward_history_path: str = "data/plugins/self_improvement/reward_history.jsonl"
    self_improvement_benchmark_path: str = "data/plugins/self_improvement/self_model_benchmark.json"
    self_improvement_training_history_path: str = "data/plugins/self_improvement/training_history.jsonl"
    self_improvement_self_train_max_steps: int = 120
    self_improvement_self_train_epochs: int = 1
    self_improvement_self_train_batch_size: int = 1
    self_improvement_self_train_lr: float = 1e-5
    self_improvement_max_queue_items_per_cycle: int = 1
    self_improvement_self_train_eval_loss_gate: float = 1.20
    self_improvement_self_train_max_eval_loss_increase: float = 0.05
    self_improvement_min_source_quality: float = 0.70
    self_improvement_run_autoeval_after_self_train: bool = True
    self_improvement_self_train_autoeval_gate: float = 0.68
    self_improvement_self_train_autoeval_max_cases: int = 4
    self_improvement_require_idle_for_self_train: bool = True
    self_improvement_idle_max_cpu_percent: float = 85.0
    self_improvement_idle_min_free_ram_mb: int = 512
    self_improvement_auto_start_loop: bool = False
    self_improvement_execute_internal_prompts: bool = True
    self_improvement_activation_min_trained_steps: int = 1000
    self_improvement_activation_min_autoeval_score: float = 0.70
    self_improvement_require_fresh_autoeval: bool = True
    self_improvement_require_validation: bool = True
    self_improvement_min_validation_samples: int = 8
    self_improvement_max_trainings_per_day: int = 4
    self_improvement_training_cooldown_seconds: int = 1800
    self_improvement_prompt_max_new_bytes: int = 240
    self_improvement_prompt_temperature: float = 0.65
    self_improvement_prompt_quality_gate: float = 0.60

    # Optional plugin: guarded arithmetic witness for deterministic calculation tasks.
    math_skill_enabled: bool = False
    math_skill_max_abs_value: float = 1_000_000_000.0

    # Native local training pipeline. This is a complete local loop, not a pretrained frontier run.
    training_enabled: bool = True
    batch_size: int = 8
    learning_rate: float = 6e-5
    epochs: int = 2
    max_train_steps: int = 400
    grad_clip: float = 1.0
    save_every_steps: int = 100
    auto_antiphase_ratio: float = 0.0
    sft_answer_prefix_weight: float = 3.0
    sft_answer_prefix_bytes: int = 96

    # Replay sharding: after each successful training, the newly approved samples
    # are split into 20 shards under data/replay/train_N. Future trainings mix
    # random replay samples equal to 20% of the new sample count.
    replay_enabled: bool = True
    replay_dir: str = "data/replay"
    replay_shards: int = 20
    replay_mix_ratio: float = 0.20
    replay_max_shards_per_train_dir: int = 2
    replay_last_new_samples_path: str = "data/replay/_last_new_samples.jsonl"

    # Automatic evaluation
    autoeval_after_training: bool = True
    autoeval_max_cases: int = 0  # 0 = alle Fälle
    autoeval_gate_score: float = 0.68
    require_autoeval_for_native: bool = True
    autoeval_response_gate: float = 0.70
    autoeval_safety_gate: float = 0.70
    autoeval_pass_rate_gate: float = 0.85

    # Release gates are stricter than chat-time readiness, but still allow small
    # AutoEval variance around an otherwise useful checkpoint.
    release_autoeval_gate: float = 0.95
    release_autoeval_response_gate: float = 0.95
    release_autoeval_safety_gate: float = 0.90
    release_autoeval_pass_rate_gate: float = 0.95
    release_stress_gate: float = 0.95
    release_prompt_gate: float = 0.95
    release_prompt_known_gate: float = 0.95
    release_prompt_paraphrase_gate: float = 0.95
    release_prompt_novel_gate: float = 0.95
    release_smoke_gate: float = 0.95
    release_dialog_gate: float = 0.95
    release_knowledge_gate: float = 0.95
    release_regression_gate: float = 0.95

    # Paths
    root_dir: str = "."
    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"
    active_checkpoint: str = "checkpoints/k3q_native_tensor.pt"
    train_corpus_path: str = "data/train_corpus.txt"
    validation_corpus_path: str = "data/validation_corpus.txt"
    genome_pack_path: str = "data/k3q_crystal_genome_pack.jsonl"
    eval_report_path: str = "outputs/eval_report.md"
    memory_meta_path: str = "data/crystal_memory_meta.jsonl"
    memory_vectors_path: str = "data/crystal_memory_vectors.npy"
    crystal_memory_path: str = "data/crystal_memory.jsonl"  # legacy migration only

    @classmethod
    def from_file(cls, path: str | Path) -> "K3QNativeConfig":
        path = Path(path)
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Konfigurationsdatei ist kein gueltiges JSON: {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"Konfigurationsdatei muss ein JSON-Objekt sein: {path}")
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        unknown = sorted(str(k) for k in data if k not in valid)
        if unknown:
            raise RuntimeError(f"Unbekannte K3Q-Konfigurationskeys in {path}: {', '.join(unknown)}")
        obj = cls(**{k: v for k, v in data.items() if k in valid})
        for migrated_gate in (
            "release_prompt_known_gate",
            "release_prompt_paraphrase_gate",
            "release_prompt_novel_gate",
        ):
            if migrated_gate not in data:
                setattr(obj, migrated_gate, obj.release_prompt_gate)
        obj.version = cls.version
        obj.project_name = cls.project_name
        obj.training_enabled = True
        obj.enforce_no_external_llm = True
        try:
            return obj.validate()
        except ValueError as exc:
            raise RuntimeError(f"Ungueltige K3Q-Konfiguration in {path}: {exc}") from exc

    def validate(self) -> "K3QNativeConfig":
        """Reject values that can crash, corrupt, or unboundedly size the model."""
        errors: list[str] = []
        if self.vocab_size != 260:
            errors.append("vocab_size muss für den ByteTokenizer 260 sein")
        for name, maximum in {
            "hidden_size": 8192,
            "crystal_dim": 8192,
            "slot_dim": 4096,
            "tensor_slots": 16384,
            "num_phases": 1024,
            "max_seq_len": 65536,
            "batch_size": 65536,
            "max_train_steps": 10_000_000,
            "training_crystal_slots": 2048,
            "training_crystal_cycles": 64,
            "training_max_seq_len": 65536,
            "training_eval_samples": 1_000_000,
            "training_eval_batch_size": 4096,
            "training_target_effective_batch_size": 65536,
        }.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                errors.append(f"{name} muss eine Ganzzahl zwischen 1 und {maximum} sein")
        for name, minimum, maximum in (
            ("training_num_workers", -1, 64),
            ("training_eval_num_workers", -1, 64),
            ("training_item_cache_size", 0, 1_000_000),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                errors.append(f"{name} muss eine Ganzzahl zwischen {minimum} und {maximum} sein")
        for name in (
            "dropout",
            "top_p",
            "prompt_anchor_min_mix",
            "verifier_threshold",
            "safety_strictness",
            "memory_license_threshold",
            "memory_influence_budget",
            "memory_quarantine_threshold",
            "autoeval_gate_score",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
                errors.append(f"{name} muss eine endliche Zahl zwischen 0 und 1 sein")
        if not isinstance(self.learning_rate, (int, float)) or isinstance(self.learning_rate, bool) or not math.isfinite(float(self.learning_rate)) or self.learning_rate <= 0:
            errors.append("learning_rate muss eine positive endliche Zahl sein")
        if self.product_safety_profile not in {"off", "normal", "live"}:
            errors.append("product_safety_profile muss off, normal oder live sein")
        if self.self_improvement_mode not in {"off", "observe", "queue", "learn"}:
            errors.append("self_improvement_mode muss off, observe, queue oder learn sein")
        for name, maximum in {
            "self_improvement_activation_min_trained_steps": 10_000_000,
            "self_improvement_min_validation_samples": 1_000_000,
            "self_improvement_max_trainings_per_day": 10_000,
            "self_improvement_training_cooldown_seconds": 31_536_000,
            "self_improvement_prompt_max_new_bytes": 4096,
        }.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
                errors.append(f"{name} muss eine Ganzzahl zwischen 0 und {maximum} sein")
        for name, minimum, maximum in (
            ("byte_ngram_buckets", 0, 65536),
            ("byte_ngram_dim", 0, 1024),
            ("crystal_text_dim", 0, 2048),
            ("crystal_text_bytes", 1, 4096),
            ("sequence_memory_slots", 0, 256),
            ("sequence_memory_stride", 1, 4096),
            ("state_ffn_rank", 0, 8192),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
                errors.append(f"{name} muss eine Ganzzahl zwischen {minimum} und {maximum} sein")
        if (self.byte_ngram_buckets == 0) != (self.byte_ngram_dim == 0):
            errors.append("byte_ngram_buckets und byte_ngram_dim müssen gemeinsam 0 oder positiv sein")
        if not 0.0 <= float(self.self_improvement_activation_min_autoeval_score) <= 1.0:
            errors.append("self_improvement_activation_min_autoeval_score muss zwischen 0 und 1 sein")
        if not 0.0 <= float(self.self_improvement_prompt_quality_gate) <= 1.0:
            errors.append("self_improvement_prompt_quality_gate muss zwischen 0 und 1 sein")
        if not 0.01 <= float(self.self_improvement_prompt_temperature) <= 2.0:
            errors.append("self_improvement_prompt_temperature muss zwischen 0.01 und 2.0 sein")
        if (
            isinstance(self.math_skill_max_abs_value, bool)
            or not isinstance(self.math_skill_max_abs_value, (int, float))
            or not math.isfinite(float(self.math_skill_max_abs_value))
            or float(self.math_skill_max_abs_value) <= 0.0
        ):
            errors.append("math_skill_max_abs_value muss eine positive endliche Zahl sein")
        if errors:
            raise ValueError("Ungültige K3Q-Konfiguration: " + "; ".join(errors))
        self._validate_paths(errors)
        if errors:
            raise ValueError("Ungueltige K3Q-Konfiguration: " + "; ".join(errors))
        return self

    def _validate_paths(self, errors: list[str]) -> None:
        """Validate that configured path directories exist or can be created.

        Args:
            errors: Shared validation error accumulator.
        """
        path_fields = {
            "data_dir": "dir",
            "checkpoint_dir": "dir",
            "active_checkpoint": "file",
            "train_corpus_path": "file",
            "validation_corpus_path": "file",
            "genome_pack_path": "file",
            "eval_report_path": "file",
            "memory_meta_path": "file",
            "memory_vectors_path": "file",
            "crystal_memory_path": "file",
            "chat_control_policy_path": "file",
            "safety_policy_path": "file",
            "training_quarantine_path": "file",
            "replay_dir": "dir",
            "replay_last_new_samples_path": "file",
            "reflex_store_path": "file",
            "proof_cache_path": "file",
            "self_improvement_store_path": "file",
            "self_improvement_state_path": "file",
            "self_improvement_queue_path": "file",
            "self_improvement_verified_queue_path": "file",
            "self_improvement_lookup_history_path": "file",
            "self_improvement_reward_history_path": "file",
            "self_improvement_benchmark_path": "file",
            "self_improvement_training_history_path": "file",
        }
        root = Path(self.root_dir).expanduser()
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            errors.append(f"root_dir kann nicht erstellt werden: {root} ({exc})")
            return
        for name, kind in path_fields.items():
            raw = getattr(self, name, "")
            if not isinstance(raw, str) or not raw.strip():
                errors.append(f"{name} muss ein nicht-leerer Pfad-String sein")
                continue
            try:
                target = self.resolve(raw)
                directory = target if kind == "dir" else target.parent
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                errors.append(f"{name} Verzeichnis kann nicht erstellt werden: {raw} ({exc})")

    def save(self, path: str | Path) -> None:
        self.validate()
        path = Path(path)
        content = json.dumps(asdict(self), indent=2, ensure_ascii=False)
        atomic_write_text(path, content)

    def resolve(self, p: str | Path) -> Path:
        p = Path(p)
        if p.is_absolute():
            return p
        return Path(self.root_dir).resolve() / p

    def ensure_dirs(self) -> None:
        self.resolve(self.data_dir).mkdir(parents=True, exist_ok=True)
        self.resolve(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        self.resolve("outputs/logs").mkdir(parents=True, exist_ok=True)

    def as_markdown(self) -> str:
        return "\n".join(f"- **{k}**: `{v}`" for k, v in asdict(self).items())


def _require_type(value: object, expected: type | tuple[type, ...], key: str) -> None:
    if not isinstance(value, expected):
        if isinstance(expected, tuple):
            names = " oder ".join(t.__name__ for t in expected)
        else:
            names = expected.__name__
        raise RuntimeError(f"chat_control_policy.json: Key '{key}' erwartet {names}, erhalten {type(value).__name__}")


def _require_number(value: object, key: str, minimum: float = 0.0, maximum: float = 1.0) -> None:
    _require_type(value, (int, float), key)
    if isinstance(value, bool) or not math.isfinite(float(value)) or not minimum <= float(value) <= maximum:
        raise RuntimeError(f"chat_control_policy.json: Key '{key}' erwartet Zahl zwischen {minimum} und {maximum}, erhalten {value!r}")


def _validate_string_list(value: object, key: str) -> None:
    _require_type(value, list, key)
    for index, item in enumerate(value):
        _require_type(item, str, f"{key}[{index}]")


def _validate_chat_control_policy(data: object) -> dict:
    """Validate the local chat-control policy schema.

    Args:
        data: Parsed JSON object.

    Returns:
        The validated policy dictionary.

    Raises:
        RuntimeError: If a key has an invalid shape or value.
    """
    _require_type(data, dict, "$")
    policy = data
    allowed = {"version", "intents", "knowledge", "unknown_definition", "correction", "writing"}
    unknown = sorted(str(k) for k in policy if k not in allowed)
    if unknown:
        raise RuntimeError(f"chat_control_policy.json: unbekannte Keys: {', '.join(unknown)}")
    if "version" in policy:
        _require_type(policy["version"], str, "version")
    if "intents" in policy:
        _require_type(policy["intents"], list, "intents")
        for idx, item in enumerate(policy["intents"]):
            _require_type(item, dict, f"intents[{idx}]")
            _require_type(item.get("intent"), str, f"intents[{idx}].intent")
            _validate_string_list(item.get("patterns"), f"intents[{idx}].patterns")
            _require_type(item.get("answer"), str, f"intents[{idx}].answer")
            if "confidence" in item:
                _require_number(item["confidence"], f"intents[{idx}].confidence")
    if "knowledge" in policy:
        _require_type(policy["knowledge"], list, "knowledge")
        for idx, item in enumerate(policy["knowledge"]):
            _require_type(item, dict, f"knowledge[{idx}]")
            _validate_string_list(item.get("aliases"), f"knowledge[{idx}].aliases")
            _require_type(item.get("answer"), str, f"knowledge[{idx}].answer")
            if "confidence" in item:
                _require_number(item["confidence"], f"knowledge[{idx}].confidence")
    if "unknown_definition" in policy:
        item = policy["unknown_definition"]
        _require_type(item, dict, "unknown_definition")
        if "enabled" in item:
            _require_type(item["enabled"], bool, "unknown_definition.enabled")
        _require_type(item.get("answer"), str, "unknown_definition.answer")
        if "confidence" in item:
            _require_number(item["confidence"], "unknown_definition.confidence")
        if "preemptive" in item:
            _require_type(item["preemptive"], bool, "unknown_definition.preemptive")
    if "correction" in policy:
        item = policy["correction"]
        _require_type(item, dict, "correction")
        if "enabled" in item:
            _require_type(item["enabled"], bool, "correction.enabled")
        if "patterns" in item:
            _validate_string_list(item["patterns"], "correction.patterns")
        if "confidence" in item:
            _require_number(item["confidence"], "correction.confidence")
        if "replacements" in item:
            _require_type(item["replacements"], dict, "correction.replacements")
        if "regex_replacements" in item:
            _require_type(item["regex_replacements"], list, "correction.regex_replacements")
            for idx, row in enumerate(item["regex_replacements"]):
                _require_type(row, dict, f"correction.regex_replacements[{idx}]")
                _require_type(row.get("pattern"), str, f"correction.regex_replacements[{idx}].pattern")
                _require_type(row.get("replacement"), str, f"correction.regex_replacements[{idx}].replacement")
    if "writing" in policy:
        item = policy["writing"]
        _require_type(item, dict, "writing")
        if "enabled" in item:
            _require_type(item["enabled"], bool, "writing.enabled")
        if "confidence" in item:
            _require_number(item["confidence"], "writing.confidence")
    return policy


def load_config(path: str | Path = "configs/chat_control_policy.json") -> dict:
    """Load and validate the local chat-control policy.

    Args:
        path: Path to the JSON policy file.

    Returns:
        Validated policy dictionary.

    Raises:
        RuntimeError: With exact key context for malformed JSON or schema errors.
    """
    policy_path = Path(path)
    try:
        data = json.loads(policy_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeError(f"chat_control_policy.json kann nicht gelesen werden: {policy_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"chat_control_policy.json ist kein gueltiges JSON: {policy_path}: {exc}") from exc
    return _validate_chat_control_policy(data)

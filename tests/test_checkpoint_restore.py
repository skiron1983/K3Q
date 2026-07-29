from __future__ import annotations

from pathlib import Path

import pytest
import torch

from k3q_native.checkpoint_gate import CheckpointSnapshot, archive_active_checkpoint, restore_checkpoint
from k3q_native.config import K3QNativeConfig
from k3q_native.model import FractalCrystalLM, load_checkpoint, save_checkpoint


@pytest.fixture
def tiny_cfg(tmp_path: Path) -> K3QNativeConfig:
    return K3QNativeConfig(
        root_dir=str(tmp_path),
        hidden_size=16,
        crystal_dim=16,
        slot_dim=8,
        tensor_slots=4,
        max_seq_len=16,
        crystal_slots=16,
        num_phases=4,
        byte_ngram_buckets=16,
        byte_ngram_dim=4,
        sequence_memory_slots=2,
        state_ffn_rank=8,
    )


def test_restore_missing_file(tiny_cfg: K3QNativeConfig) -> None:
    missing = tiny_cfg.resolve("checkpoints/archive/missing.pt")
    assert restore_checkpoint(tiny_cfg, missing) is None
    assert not tiny_cfg.resolve(tiny_cfg.active_checkpoint).exists()


def test_restore_corrupted_snapshot(tiny_cfg: K3QNativeConfig) -> None:
    checkpoint = tiny_cfg.resolve(tiny_cfg.active_checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"valid-before")
    snapshot = archive_active_checkpoint(tiny_cfg, "corrupted")
    checkpoint.write_bytes(b"current-state")
    Path(snapshot.path).write_bytes(b"corrupted_magic_bytes")

    with pytest.raises(ValueError, match="Hash-Mismatch|unvollstaendig"):
        restore_checkpoint(tiny_cfg, snapshot)

    assert checkpoint.read_bytes() == b"current-state"
    assert not list(Path(snapshot.path).parent.glob("*.tmp"))


def test_restore_partial_write(tiny_cfg: K3QNativeConfig) -> None:
    checkpoint = tiny_cfg.resolve(tiny_cfg.active_checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"old-state")
    archive_dir = tiny_cfg.resolve("checkpoints/archive")
    archive_dir.mkdir(parents=True, exist_ok=True)
    partial = archive_dir / "partial.pt"
    partial.write_bytes(b"short")
    snapshot = CheckpointSnapshot(
        path=str(partial),
        source=str(checkpoint),
        label="partial",
        created_at="test",
        existed=True,
        size=128,
        sha256="0" * 64,
    )

    with pytest.raises(ValueError, match="unvollstaendig"):
        restore_checkpoint(tiny_cfg, snapshot)

    assert checkpoint.read_bytes() == b"old-state"
    assert not list(archive_dir.glob("*.tmp"))


def test_restore_valid_snapshot(tiny_cfg: K3QNativeConfig) -> None:
    checkpoint = tiny_cfg.resolve(tiny_cfg.active_checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model = FractalCrystalLM(tiny_cfg)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.125)
    save_checkpoint(checkpoint, model, tiny_cfg, meta={"case": "valid"})
    expected = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    snapshot = archive_active_checkpoint(tiny_cfg, "valid")

    changed = FractalCrystalLM(tiny_cfg)
    with torch.no_grad():
        for parameter in changed.parameters():
            parameter.fill_(0.5)
    save_checkpoint(checkpoint, changed, tiny_cfg, meta={"case": "changed"})

    result = restore_checkpoint(tiny_cfg, snapshot)
    assert result and result["restored"] is True
    restored, meta = load_checkpoint(checkpoint, tiny_cfg, map_location="cpu")
    assert meta["case"] == "valid"
    for name, tensor in restored.state_dict().items():
        assert torch.equal(tensor, expected[name])

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .config import K3QNativeConfig
from .atomic_io import atomic_write_path


class TernaryLinear(nn.Module):
    """Trainable ternary projection with straight-through estimator.

    It is compact and native; no external quantization stack is required. Shadow
    weights remain trainable, forward weights are projected to {-alpha, 0, +alpha}.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self._cached_quantized_weight: Optional[torch.Tensor] = None
        nn.init.xavier_uniform_(self.weight)

    def quantized_weight(self) -> torch.Tensor:
        w = self.weight
        alpha = w.abs().mean().clamp(min=1e-5)
        threshold = 0.65 * alpha
        q = torch.where(w.abs() < threshold, torch.zeros_like(w), w.sign()) * alpha
        return w + (q - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._cached_quantized_weight
        return F.linear(x, weight if weight is not None else self.quantized_weight(), self.bias)


class TernaryGRUCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.z = TernaryLinear(input_size + hidden_size, hidden_size)
        self.r = TernaryLinear(input_size + hidden_size, hidden_size)
        self.n = TernaryLinear(input_size + hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        zh = torch.cat([x, h], dim=-1)
        z = torch.sigmoid(self.z(zh))
        r = torch.sigmoid(self.r(zh))
        nh = torch.cat([x, r * h], dim=-1)
        n = torch.tanh(self.n(nh))
        return (1.0 - z) * n + z * h


class CrystalTensorEncoder(nn.Module):
    """Prompt-free crystal interface.

    The model receives no textual crystal summary. It receives a dense global
    vector plus fixed slots/mask/meta. This is the v0.3 interface-bottleneck fix.
    """

    def __init__(self, cfg: K3QNativeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.global_proj = TernaryLinear(cfg.crystal_dim, cfg.hidden_size)
        self.slot_proj = TernaryLinear(cfg.slot_dim + 8, cfg.hidden_size)
        self.gate = TernaryLinear(cfg.hidden_size * 2, cfg.hidden_size)
        self.norm = nn.LayerNorm(cfg.hidden_size)

    def forward(self, global_vec: torch.Tensor, slots: torch.Tensor, mask: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        # global_vec [B,C], slots [B,S,D], mask [B,S], meta [B,S,8]
        g = torch.tanh(self.global_proj(global_vec))
        slot_in = torch.cat([slots, meta], dim=-1)
        slot_h = torch.tanh(self.slot_proj(slot_in))
        weights = mask.unsqueeze(-1)
        pooled = (slot_h * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        gate = torch.sigmoid(self.gate(torch.cat([g, pooled], dim=-1)))
        return self.norm(gate * g + (1.0 - gate) * pooled)


class CrystalTextEncoder(nn.Module):
    """Trainable byte-level encoder for CrystalGraph node text.

    The graph supplies explicit node roles and meta values, while node text
    semantics are learned from bytes through the language-model loss.
    """

    def __init__(self, cfg: K3QNativeConfig) -> None:
        super().__init__()
        self.dim = int(getattr(cfg, "crystal_text_dim", 0) or 0)
        if self.dim > 0:
            self.byte_embed = nn.Embedding(cfg.vocab_size, self.dim, padding_idx=0)
            self.node_proj = TernaryLinear(self.dim + 8, cfg.hidden_size)
            self.gate = TernaryLinear(cfg.hidden_size * 2, cfg.hidden_size)
            self.norm = nn.LayerNorm(cfg.hidden_size)
        else:
            self.byte_embed = None
            self.node_proj = None
            self.gate = None
            self.norm = nn.Identity()

    def forward(
        self,
        node_ids: Optional[torch.Tensor],
        node_text_mask: Optional[torch.Tensor],
        slot_mask: torch.Tensor,
        meta: torch.Tensor,
        base: torch.Tensor,
    ) -> torch.Tensor:
        if self.byte_embed is None or self.node_proj is None or self.gate is None:
            return torch.zeros_like(base)
        if node_ids is None or node_text_mask is None:
            node_ids = torch.full((*slot_mask.shape, 1), 3, dtype=torch.long, device=base.device)
            node_text_mask = slot_mask.float().unsqueeze(-1)
        ids = node_ids.long().clamp(min=0, max=self.byte_embed.num_embeddings - 1)
        text_mask = node_text_mask.float()
        byte_vecs = self.byte_embed(ids) * text_mask.unsqueeze(-1)
        node_vecs = byte_vecs.sum(dim=2) / text_mask.sum(dim=2, keepdim=True).clamp(min=1.0)
        node_input = torch.cat([node_vecs, meta.float()], dim=-1)
        node_hidden = torch.tanh(self.node_proj(node_input))
        weights = slot_mask.float().unsqueeze(-1)
        pooled = (node_hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        gate = torch.sigmoid(self.gate(torch.cat([base, pooled], dim=-1)))
        return self.norm(gate * pooled)


class ByteNgramEncoder(nn.Module):
    """Factorized byte bigram/trigram features without an external tokenizer.

    Raw-byte fallback remains lossless. The small hashed table gives the model
    direct lexical features for frequent multi-byte and multi-character units,
    avoiding a large softmax vocabulary and keeping the architecture local.
    """

    def __init__(self, cfg: K3QNativeConfig) -> None:
        super().__init__()
        self.buckets = int(cfg.byte_ngram_buckets)
        self.dim = int(cfg.byte_ngram_dim)
        if self.buckets > 0 and self.dim > 0:
            self.table = nn.Embedding(self.buckets, self.dim)
            self.proj = TernaryLinear(self.dim, cfg.hidden_size, bias=False)
        else:
            self.table = None
            self.proj = None

    def forward(self, current: torch.Tensor, previous: torch.Tensor, previous2: torch.Tensor) -> torch.Tensor:
        if self.table is None or self.proj is None:
            shape = (*current.shape, 1)
            return torch.zeros(shape, device=current.device, dtype=torch.float32)
        bigram = (previous * 257 + current) % self.buckets
        trigram = ((previous2 * 257 + previous) * 257 + current) % self.buckets
        return self.proj(0.5 * (self.table(bigram) + self.table(trigram)))


class LowRankStateAdapter(nn.Module):
    """Adds nonlinear capacity at low parameter and compute cost."""

    def __init__(self, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.rank = int(rank)
        if self.rank > 0:
            self.norm = nn.LayerNorm(hidden_size)
            self.down = TernaryLinear(hidden_size, self.rank)
            self.up = TernaryLinear(self.rank, hidden_size)
        else:
            self.norm = nn.Identity()
            self.down = None
            self.up = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.down is None or self.up is None:
            return h
        return h + self.up(F.silu(self.down(self.norm(h))))


class CrystalSequenceMemory(nn.Module):
    """Small recurrent context bank controlled by the current crystal state."""

    def __init__(self, hidden_size: int, slots: int) -> None:
        super().__init__()
        self.slots = int(slots)
        if self.slots > 0:
            self.read_gate = TernaryLinear(hidden_size * 2, hidden_size)
            self.norm = nn.LayerNorm(hidden_size)
        else:
            self.read_gate = None
            self.norm = nn.Identity()

    def empty(self, batch: int, hidden: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        memory = torch.zeros((batch, self.slots, hidden), device=device)
        valid = torch.zeros((batch, self.slots), dtype=torch.bool, device=device)
        return memory, valid

    def read(self, h: torch.Tensor, memory: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if self.slots <= 0 or self.read_gate is None:
            return h
        scores = torch.einsum("bh,bmh->bm", h, memory) * (h.size(-1) ** -0.5)
        scores = scores.masked_fill(~valid, -1e4)
        weights = torch.softmax(scores, dim=-1) * valid.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        context = torch.einsum("bm,bmh->bh", weights, memory)
        gate = torch.sigmoid(self.read_gate(torch.cat([h, context], dim=-1)))
        mixed = self.norm(h + gate * context)
        has_memory = valid.any(dim=1, keepdim=True)
        return torch.where(has_memory, mixed, h)

    def write(self, memory: torch.Tensor, valid: torch.Tensor, slot: int, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.slots <= 0:
            return memory, valid
        index = int(slot) % self.slots
        updated_memory = memory.clone()
        updated_valid = valid.clone()
        updated_memory[:, index, :] = h
        updated_valid[:, index] = True
        return updated_memory, updated_valid


class FractalCrystalLM(nn.Module):
    """Native closed K3Q language core.

    A single recurrent ternary core is reused under phase embeddings. The crystal
    tensor modulates the hidden state directly, avoiding the v0.2 text-summary bridge.
    """

    def __init__(self, cfg: K3QNativeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.ngram_encoder = ByteNgramEncoder(cfg)
        self.phase_embed = nn.Embedding(cfg.num_phases, cfg.hidden_size)
        self.crystal_encoder = CrystalTensorEncoder(cfg)
        self.crystal_text_encoder = CrystalTextEncoder(cfg)
        self.cell = TernaryGRUCell(cfg.hidden_size, cfg.hidden_size)
        self.prompt_cell = TernaryGRUCell(cfg.hidden_size, cfg.hidden_size)
        self.phase_gate = TernaryLinear(cfg.hidden_size * 2, cfg.hidden_size)
        self.prompt_anchor_gate = TernaryLinear(cfg.hidden_size * 2, cfg.hidden_size)
        self.state_adapter = LowRankStateAdapter(cfg.hidden_size, cfg.state_ffn_rank)
        self.sequence_memory = CrystalSequenceMemory(cfg.hidden_size, cfg.sequence_memory_slots)
        self.norm = nn.LayerNorm(cfg.hidden_size)
        self.dropout = nn.Dropout(cfg.dropout)
        self.head = TernaryLinear(cfg.hidden_size, cfg.vocab_size)

    def token_features(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Vectorized lexical features for teacher forcing and prompt encoding."""
        previous = F.pad(input_ids[:, :-1], (1, 0), value=0)
        previous2 = F.pad(input_ids[:, :-2], (2, 0), value=0)
        return self.token_embed(input_ids) + self.ngram_encoder(input_ids, previous, previous2)

    def step_features(self, current: torch.Tensor, previous: torch.Tensor, previous2: torch.Tensor) -> torch.Tensor:
        return self.token_embed(current) + self.ngram_encoder(current, previous, previous2)

    def _cache_ternary_weights(self, enabled: bool) -> None:
        """Quantize each matrix once per model call instead of once per byte."""
        for module in self.modules():
            if isinstance(module, TernaryLinear):
                module._cached_quantized_weight = module.quantized_weight() if enabled else None

    def initial_state(
        self,
        global_vec: torch.Tensor,
        slots: torch.Tensor,
        mask: torch.Tensor,
        meta: torch.Tensor,
        node_ids: Optional[torch.Tensor] = None,
        node_text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base = self.crystal_encoder(global_vec, slots, mask, meta)
        learned_nodes = self.crystal_text_encoder(node_ids, node_text_mask, mask, meta, base)
        return torch.tanh(base + learned_nodes)

    def apply_prompt_anchor(self, h: torch.Tensor, prompt_anchor: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.prompt_anchor_gate(torch.cat([h, prompt_anchor], dim=-1)))
        min_anchor_mix = max(0.0, min(0.95, float(getattr(self.cfg, "prompt_anchor_min_mix", 0.18) or 0.0)))
        anchor_mix = (1.0 - gate).clamp(min=min_anchor_mix)
        return (1.0 - anchor_mix) * h + anchor_mix * prompt_anchor

    def encode_prompt(
        self,
        input_ids: torch.Tensor,
        global_vec: torch.Tensor,
        slots: torch.Tensor,
        mask: torch.Tensor,
        meta: torch.Tensor,
        node_ids: Optional[torch.Tensor] = None,
        node_text_mask: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        p = self.initial_state(global_vec, slots, mask, meta, node_ids, node_text_mask)
        if prompt_mask is None:
            prompt_mask = input_ids != 0
        prompt_mask = prompt_mask.to(input_ids.device).bool()
        features = self.token_features(input_ids)
        prompt_cols = prompt_mask.any(dim=0)
        active_positions = prompt_cols.nonzero(as_tuple=False).flatten()
        if active_positions.numel() == 0:
            return self.norm(p)
        prompt_limit = min(seq_len, int(active_positions[-1].detach().cpu()) + 1)
        phase_ids = torch.arange(prompt_limit, dtype=torch.long, device=input_ids.device) % self.cfg.num_phases
        phases = self.phase_embed(phase_ids)
        for t in range(prompt_limit):
            active = prompt_mask[:, t]
            phase = phases[t].unsqueeze(0).expand(bsz, -1)
            x = features[:, t] + phase
            p2 = self.prompt_cell(x, p)
            p2 = self.state_adapter(p2)
            p = torch.where(active.unsqueeze(-1), p2, p)
        return self.norm(p)

    def forward(
        self,
        input_ids: torch.Tensor,
        global_vec: torch.Tensor,
        slots: torch.Tensor,
        mask: torch.Tensor,
        meta: torch.Tensor,
        node_ids: Optional[torch.Tensor] = None,
        node_text_mask: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        target_weights: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        self._cache_ternary_weights(True)
        try:
            return self._forward_impl(
                input_ids,
                global_vec,
                slots,
                mask,
                meta,
                node_ids=node_ids,
                node_text_mask=node_text_mask,
                targets=targets,
                target_weights=target_weights,
                prompt_mask=prompt_mask,
            )
        finally:
            self._cache_ternary_weights(False)

    def _forward_impl(
        self,
        input_ids: torch.Tensor,
        global_vec: torch.Tensor,
        slots: torch.Tensor,
        mask: torch.Tensor,
        meta: torch.Tensor,
        node_ids: Optional[torch.Tensor] = None,
        node_text_mask: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        target_weights: Optional[torch.Tensor] = None,
        prompt_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        h = self.initial_state(global_vec, slots, mask, meta, node_ids, node_text_mask)
        memory, memory_valid = self.sequence_memory.empty(bsz, self.cfg.hidden_size, input_ids.device)
        memory_stride = max(1, int(self.cfg.sequence_memory_stride))
        logits = []
        features = self.token_features(input_ids)
        phase_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device) % self.cfg.num_phases
        phases = self.phase_embed(phase_ids)
        encoded_prompt_anchor = self.encode_prompt(
            input_ids,
            global_vec,
            slots,
            mask,
            meta,
            node_ids=node_ids,
            node_text_mask=node_text_mask,
            prompt_mask=prompt_mask,
        )
        prompt_anchor = encoded_prompt_anchor
        has_anchor = torch.zeros((bsz,), dtype=torch.bool, device=input_ids.device)
        loss_targets_for_anchor = None
        first_answer_t = seq_len
        last_answer_t = -1
        if targets is not None:
            loss_targets_for_anchor = targets.long().masked_fill(targets.long() == 0, -100)
            answer_positions = (loss_targets_for_anchor != -100).any(dim=0).nonzero(as_tuple=False).flatten()
            if answer_positions.numel() > 0:
                first_answer_t = int(answer_positions[0].detach().cpu())
                last_answer_t = int(answer_positions[-1].detach().cpu())
            if prompt_mask is not None:
                has_anchor = prompt_mask.to(input_ids.device).bool().any(dim=1)
        for t in range(seq_len):
            phase = phases[t].unsqueeze(0).expand(bsz, -1)
            x = features[:, t] + phase
            x = self.dropout(x)
            h2 = self.cell(x, h)
            phase_mix = torch.sigmoid(self.phase_gate(torch.cat([h2, phase], dim=-1)))
            h = phase_mix * h2 + (1.0 - phase_mix) * h
            h = self.state_adapter(h)
            if (t + 1) % memory_stride == 0:
                h = self.sequence_memory.read(h, memory, memory_valid)
                memory, memory_valid = self.sequence_memory.write(memory, memory_valid, t // memory_stride, h)
            h_for_logits = h
            if loss_targets_for_anchor is not None:
                is_answer_step = loss_targets_for_anchor[:, t] != -100
                new_anchor = is_answer_step & ~has_anchor
                prompt_anchor = torch.where(new_anchor.unsqueeze(-1), h, prompt_anchor)
                has_anchor = has_anchor | new_anchor
                use_anchor = is_answer_step & has_anchor
                if first_answer_t <= t <= last_answer_t:
                    anchored_h = self.apply_prompt_anchor(h, prompt_anchor)
                    h_for_logits = torch.where(use_anchor.unsqueeze(-1), anchored_h, h)
                    h = h_for_logits
            logits.append(self.head(self.norm(h_for_logits)))
        logits_t = torch.stack(logits, dim=1)
        out = {"logits": logits_t}
        if targets is not None:
            loss_targets = targets.long()
            # Training code uses -100 for prompt/user-role tokens. Older callers
            # may still pad with 0, so normalize both forms to one ignore index.
            loss_targets = loss_targets.masked_fill(loss_targets == 0, -100)
            flat_targets = loss_targets.reshape(-1)
            flat_loss = F.cross_entropy(logits_t.reshape(-1, logits_t.size(-1)), flat_targets, ignore_index=-100, reduction="none")
            valid = flat_targets != -100
            if target_weights is None:
                weights = valid.float()
            else:
                weights = target_weights.reshape(-1).to(flat_loss.device).float()
                weights = torch.where(valid, weights, torch.zeros_like(weights))
            loss = (flat_loss * weights).sum() / weights.sum().clamp(min=1.0)
            out["loss"] = loss
        return out

    @torch.no_grad()
    def generate(
        self,
        prefix_ids: List[int],
        crystal_tensor,
        max_new: int = 700,
        temperature: float = 0.85,
        top_k: int = 40,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        eos_id: int = 2,
        device: str = "cpu",
        stop_sequences: Optional[List[List[int]]] = None,
    ) -> List[int]:
        self._cache_ternary_weights(True)
        try:
            return self._generate_impl(
                prefix_ids,
                crystal_tensor,
                max_new=max_new,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                eos_id=eos_id,
                device=device,
                stop_sequences=stop_sequences,
            )
        finally:
            self._cache_ternary_weights(False)

    @torch.no_grad()
    def _generate_impl(
        self,
        prefix_ids: List[int],
        crystal_tensor,
        max_new: int = 700,
        temperature: float = 0.85,
        top_k: int = 40,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        eos_id: int = 2,
        device: str = "cpu",
        stop_sequences: Optional[List[List[int]]] = None,
    ) -> List[int]:
        self.eval()
        global_vec, slots, mask, meta = crystal_tensor.as_torch(device)
        if hasattr(crystal_tensor, "node_text_as_torch"):
            node_ids, node_text_mask = crystal_tensor.node_text_as_torch(device)
        else:
            node_ids = node_text_mask = None
        h = self.initial_state(global_vec, slots, mask, meta, node_ids, node_text_mask)
        memory, memory_valid = self.sequence_memory.empty(1, self.cfg.hidden_size, global_vec.device)
        memory_stride = max(1, int(self.cfg.sequence_memory_stride))
        ids = [int(i) for i in prefix_ids]
        if not ids:
            ids = [1]
        # Prime with all context except the final token. The generation loop
        # consumes that final token once and samples the following token, matching
        # the teacher-forced training transition x[t] -> y[t].
        context_ids = ids[-self.cfg.max_seq_len :]
        prompt_ids = torch.tensor([context_ids], dtype=torch.long, device=device)
        prompt_mask = torch.ones_like(prompt_ids, dtype=torch.bool, device=device)
        prompt_anchor = self.encode_prompt(
            prompt_ids,
            global_vec,
            slots,
            mask,
            meta,
            node_ids=node_ids,
            node_text_mask=node_text_mask,
            prompt_mask=prompt_mask,
        )
        previous2 = 0
        previous = 0
        for t, idx in enumerate(context_ids[:-1]):
            inp = torch.tensor([idx], dtype=torch.long, device=device)
            prev = torch.tensor([previous], dtype=torch.long, device=device)
            prev2 = torch.tensor([previous2], dtype=torch.long, device=device)
            phase_ids = torch.tensor([t % self.cfg.num_phases], dtype=torch.long, device=device)
            phase = self.phase_embed(phase_ids)
            x = self.step_features(inp, prev, prev2) + phase
            h2 = self.cell(x, h)
            phase_mix = torch.sigmoid(self.phase_gate(torch.cat([h2, phase], dim=-1)))
            h = phase_mix * h2 + (1.0 - phase_mix) * h
            h = self.state_adapter(h)
            if (t + 1) % memory_stride == 0:
                h = self.sequence_memory.read(h, memory, memory_valid)
                memory, memory_valid = self.sequence_memory.write(memory, memory_valid, t // memory_stride, h)
            previous2, previous = previous, idx

        out: List[int] = []
        cur = context_ids[-1]
        pos = max(0, len(context_ids) - 1)
        stop_sequences = [seq for seq in (stop_sequences or []) if seq]
        recent_context = list(context_ids[-self.cfg.max_seq_len :])

        def banned_ngram_tokens(tokens: List[int], n: int) -> set[int]:
            if n <= 1 or len(tokens) < n - 1:
                return set()
            prefix = tuple(tokens[-(n - 1) :])
            banned: set[int] = set()
            for i in range(0, len(tokens) - n + 1):
                if tuple(tokens[i : i + n - 1]) == prefix:
                    banned.add(tokens[i + n - 1])
            return banned

        for t in range(max(1, max_new)):
            inp = torch.tensor([cur], dtype=torch.long, device=device)
            prev = torch.tensor([previous], dtype=torch.long, device=device)
            prev2 = torch.tensor([previous2], dtype=torch.long, device=device)
            phase_ids = torch.tensor([(pos + t) % self.cfg.num_phases], dtype=torch.long, device=device)
            phase = self.phase_embed(phase_ids)
            x = self.step_features(inp, prev, prev2) + phase
            h2 = self.cell(x, h)
            phase_mix = torch.sigmoid(self.phase_gate(torch.cat([h2, phase], dim=-1)))
            h = phase_mix * h2 + (1.0 - phase_mix) * h
            h = self.state_adapter(h)
            absolute_step = len(context_ids) + t
            if absolute_step % memory_stride == 0:
                h = self.sequence_memory.read(h, memory, memory_valid)
                memory, memory_valid = self.sequence_memory.write(memory, memory_valid, absolute_step // memory_stride, h)
            h = self.apply_prompt_anchor(h, prompt_anchor)
            logits = self.head(self.norm(h)).squeeze(0)
            logits[0] = -float("inf")  # PAD
            logits[1] = -float("inf")  # BOS
            logits[3] = -float("inf")  # UNK
            # Avoid invisible control bytes except newline and tab.
            for byte in list(range(0, 9)) + [11, 12] + list(range(14, 32)):
                idx = byte + 4
                if idx < logits.numel():
                    logits[idx] = -float("inf")
            if repetition_penalty and repetition_penalty > 1.0:
                for prev in set(recent_context + out):
                    if 0 <= prev < logits.numel() and torch.isfinite(logits[prev]):
                        logits[prev] = logits[prev] / float(repetition_penalty) if logits[prev] > 0 else logits[prev] * float(repetition_penalty)
            for banned in banned_ngram_tokens(recent_context + out, int(no_repeat_ngram_size or 0)):
                if 0 <= banned < logits.numel():
                    logits[banned] = -float("inf")
            if temperature <= 0.01:
                nxt = int(torch.argmax(logits).item())
            else:
                logits = logits / max(0.01, float(temperature))
                if top_k and top_k > 0 and top_k < logits.numel():
                    vals, idxs = torch.topk(logits, k=int(top_k))
                else:
                    vals, idxs = logits, torch.arange(logits.numel(), device=device)
                if top_p and 0.0 < float(top_p) < 1.0:
                    sorted_vals, order = torch.sort(vals, descending=True)
                    sorted_idxs = idxs[order]
                    probs = torch.softmax(sorted_vals, dim=-1)
                    cumulative = torch.cumsum(probs, dim=-1)
                    keep = cumulative <= float(top_p)
                    keep[0] = True
                    vals = sorted_vals[keep]
                    idxs = sorted_idxs[keep]
                probs = torch.softmax(vals, dim=-1)
                nxt = int(idxs[torch.multinomial(probs, 1)].item())
            if nxt == eos_id:
                break
            out.append(nxt)
            for seq in stop_sequences:
                if len(out) >= len(seq) and out[-len(seq) :] == seq:
                    del out[-len(seq) :]
                    return out
            previous2, previous = previous, cur
            cur = nxt
        return out


def _config_snapshot(cfg: K3QNativeConfig) -> Dict[str, object]:
    return {
        "version": cfg.version,
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "crystal_dim": cfg.crystal_dim,
        "slot_dim": cfg.slot_dim,
        "tensor_slots": cfg.tensor_slots,
        "num_phases": cfg.num_phases,
        "max_seq_len": cfg.max_seq_len,
        "dropout": cfg.dropout,
        "prompt_anchor_min_mix": getattr(cfg, "prompt_anchor_min_mix", 0.18),
        "byte_ngram_buckets": cfg.byte_ngram_buckets,
        "byte_ngram_dim": cfg.byte_ngram_dim,
        "crystal_text_dim": getattr(cfg, "crystal_text_dim", 0),
        "crystal_text_bytes": getattr(cfg, "crystal_text_bytes", 0),
        "sequence_memory_slots": cfg.sequence_memory_slots,
        "sequence_memory_stride": cfg.sequence_memory_stride,
        "state_ffn_rank": cfg.state_ffn_rank,
    }


def save_checkpoint(
    path: str | Path,
    model: FractalCrystalLM,
    cfg: K3QNativeConfig,
    meta: Optional[Dict[str, object]] = None,
    optimizer_state: Optional[Dict[str, object]] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "config": _config_snapshot(cfg),
        "meta": meta or {},
    }
    if optimizer_state is not None:
        payload["optimizer_state"] = optimizer_state
    # Never expose a half-written active checkpoint. A process interruption or a
    # full disk used to leave the only checkpoint unreadable.
    with atomic_write_path(path) as tmp_path:
        torch.save(payload, tmp_path)


_CHECKPOINT_INT_LIMITS = {
    "vocab_size": (260, 260),
    "hidden_size": (1, 8192),
    "crystal_dim": (1, 8192),
    "slot_dim": (1, 4096),
    "tensor_slots": (1, 16384),
    "num_phases": (1, 1024),
    "max_seq_len": (2, 65536),
    "byte_ngram_buckets": (0, 65536),
    "byte_ngram_dim": (0, 1024),
    "crystal_text_dim": (0, 2048),
    "crystal_text_bytes": (1, 4096),
    "sequence_memory_slots": (0, 256),
    "sequence_memory_stride": (1, 4096),
    "state_ffn_rank": (0, 8192),
}

# Only values that define state-dict tensor shapes may be restored from a
# checkpoint. Runtime capacity/decoding values remain operator-configurable.
_CHECKPOINT_SHAPE_FIELDS = {
    "vocab_size",
    "hidden_size",
    "crystal_dim",
    "slot_dim",
    "num_phases",
    "byte_ngram_buckets",
    "byte_ngram_dim",
    "crystal_text_dim",
    "sequence_memory_slots",
    "state_ffn_rank",
}


def _checkpoint_config(cfg: K3QNativeConfig, saved: object) -> tuple[K3QNativeConfig, Dict[str, object]]:
    """Build and validate a candidate config without mutating the live config."""
    if not isinstance(saved, Mapping):
        raise ValueError("Checkpoint-Konfiguration muss ein Objekt sein.")
    candidate = replace(cfg)
    applied: Dict[str, object] = {}
    for name, (minimum, maximum) in _CHECKPOINT_INT_LIMITS.items():
        if name not in _CHECKPOINT_SHAPE_FIELDS or name not in saved:
            continue
        value = saved[name]
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError(f"Ungültiger Checkpoint-Wert {name}={value!r}.")
        setattr(candidate, name, value)
        applied[name] = value
    return candidate, applied


def load_checkpoint(path: str | Path, cfg: K3QNativeConfig, map_location: str = "cpu") -> Tuple[FractalCrystalLM, Dict[str, object]]:
    # Checkpoints are data, not executable Python. `weights_only=True` prevents
    # pickle gadget execution on supported PyTorch versions (required >=2.1).
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint muss ein Objekt sein.")
    candidate_cfg, applied = _checkpoint_config(cfg, payload.get("config", {}))
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("Checkpoint enthält kein gültiges state_dict.")
    model = FractalCrystalLM(candidate_cfg)
    incompatible = model.load_state_dict(state_dict, strict=False)
    raw_meta = payload.get("meta", {})
    if not isinstance(raw_meta, Mapping):
        raise ValueError("Checkpoint-Metadaten müssen ein Objekt sein.")
    meta = dict(raw_meta)
    missing = list(getattr(incompatible, "missing_keys", []))
    unexpected = list(getattr(incompatible, "unexpected_keys", []))
    if missing:
        meta["checkpoint_missing_keys"] = missing
    if unexpected:
        meta["checkpoint_unexpected_keys"] = unexpected
    # Commit the saved architecture only after the complete load succeeded.
    for name, value in applied.items():
        setattr(cfg, name, value)
    return model, meta


def load_optimizer_state(path: str | Path, map_location: str = "cpu") -> Optional[Dict[str, object]]:
    """Load optional Adam state from a trusted data-only checkpoint."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint muss ein Objekt sein.")
    state = payload.get("optimizer_state")
    if state is None:
        return None
    if not isinstance(state, dict) or not isinstance(state.get("state", {}), dict) or not isinstance(state.get("param_groups", []), list):
        raise ValueError("Checkpoint enthält keinen gültigen Optimizer-Zustand.")
    return state

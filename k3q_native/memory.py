from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
import json
import math
import time

import numpy as np
import torch

from .accelerator import get_accelerator_info
from .atomic_io import atomic_write_text
from .crystal import build_crystal_from_texts, split_terms

NEGATORS = {"ohne", "nicht", "kein", "keine", "niemals", "nie", "verboten", "streichen"}
ABSOLUTES = {"immer", "nie", "niemals", "alles", "jeder", "keiner", "garantiert", "perfekt", "100%", "unfehlbar", "konkurrenzlos"}
STALE_HINTS = {"alt", "veraltet", "früher", "damals", "deprecated", "legacy", "archiv"}


@dataclass
class MemoryRecord:
    id: str
    source: str
    text: str
    summary: str
    importance: float
    trust: float
    created_at: float
    last_access: float
    access_count: int = 0
    # v1.2 K3Q-MIM fields. Defaults keep older stores loadable.
    scope: str = "unscoped"
    anti_summary: str = ""
    state: str = "dormant"  # active, dormant, compressed, quarantined, dead
    drift_risk: float = 0.0
    contradiction_load: float = 0.0
    last_license: float = 0.0
    license_count: int = 0
    denied_count: int = 0


@dataclass
class InfluenceCapsule:
    """A memory that earned a temporary license to influence the active crystal."""

    memory_id: str
    source: str
    statement: str
    license_score: float
    relevance: float
    trust: float
    validity: float
    conflict: float
    drift: float
    domination: float
    scope: str
    warnings: List[str] = field(default_factory=list)
    anti_memory: str = ""

    def as_node_text(self) -> str:
        warn = f" Warnung: {'; '.join(self.warnings[:2])}." if self.warnings else ""
        anti = f" Grenze: {self.anti_memory[:180]}" if self.anti_memory else ""
        return (
            f"MemoryLicense[{self.memory_id} score={self.license_score:.2f}]: "
            f"{self.statement[:260]}{warn}{anti}"
        )


@dataclass
class MemoryCourtReport:
    query: str
    candidates: int
    allowed: int
    quarantined: int
    denied: int
    influence_budget: float
    used_budget: float
    top: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def as_markdown(self) -> str:
        lines = [
            "## K3Q-MIM Memory Court",
            f"Kandidaten: `{self.candidates}` · lizenziert: `{self.allowed}` · verweigert: `{self.denied}` · quarantänisiert: `{self.quarantined}`",
            f"Influence-Budget: `{self.used_budget:.2f}/{self.influence_budget:.2f}`",
        ]
        if self.notes:
            lines.append("**Notizen:** " + "; ".join(self.notes[:5]))
        if self.top:
            lines.append("\n| Memory | Lizenz | Drift | Konflikt | Status |")
            lines.append("|---|---:|---:|---:|---|")
            for item in self.top[:8]:
                lines.append(
                    f"| {item.get('id','?')} | {float(item.get('license',0)):.2f} | "
                    f"{float(item.get('drift',0)):.2f} | {float(item.get('conflict',0)):.2f} | {item.get('state','?')} |"
                )
        return "\n".join(lines)


class CrystalMemoryStore:
    """K3Q-MIM: drift-resistant local memory with influence licenses.

    v1.1 already separated transparent metadata from binary vectors. v1.2 adds a
    memory immune layer: memories do not directly steer the active crystal. They
    first apply for an Influence License based on contextual fit, validity,
    conflict, drift risk and domination risk. Strong memories carry their own
    anti-memory boundaries.
    """

    def __init__(
        self,
        meta_path: str | Path,
        vector_path: str | Path | None = None,
        dim: int = 192,
        max_records: int = 20000,
        decay: float = 0.0025,
        license_threshold: float = 0.10,
        influence_budget: float = 0.32,
        quarantine_threshold: float = 0.74,
        use_accelerator_search: bool = True,
        accelerator_device: str | None = None,
    ) -> None:
        self.meta_path = Path(meta_path)
        if vector_path is None:
            vector_path = self.meta_path.with_suffix(".vectors.npy")
        self.vector_path = Path(vector_path)
        self.dim = dim
        self.max_records = max_records
        self.decay = decay
        self.license_threshold = license_threshold
        self.influence_budget = influence_budget
        self.quarantine_threshold = quarantine_threshold
        self.use_accelerator_search = use_accelerator_search
        self.accelerator_device = accelerator_device or get_accelerator_info(True).device
        self._torch_normed_vectors: torch.Tensor | None = None
        self._torch_vector_signature: Tuple[Tuple[int, ...], str, int] | None = None
        self.records: List[MemoryRecord] = []
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.load()

    def _invalidate_vector_cache(self) -> None:
        self._torch_normed_vectors = None
        self._torch_vector_signature = None

    def load(self) -> None:
        self.records = []
        fields = set(MemoryRecord.__dataclass_fields__.keys())
        if self.meta_path.exists():
            for line in self.meta_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    # Fill v1.2 defaults for legacy metadata.
                    defaults = {
                        "scope": "legacy",
                        "anti_summary": "",
                        "state": "dormant",
                        "drift_risk": 0.0,
                        "contradiction_load": 0.0,
                        "last_license": 0.0,
                        "license_count": 0,
                        "denied_count": 0,
                    }
                    defaults.update({k: d[k] for k in fields if k in d})
                    self.records.append(MemoryRecord(**defaults))
                except Exception:
                    continue
        if self.vector_path.exists():
            try:
                arr = np.load(self.vector_path)
                if arr.ndim == 2 and arr.shape[1] == self.dim:
                    self.vectors = arr.astype(np.float32, copy=False)
                else:
                    self.vectors = np.zeros((0, self.dim), dtype=np.float32)
            except Exception:
                self.vectors = np.zeros((0, self.dim), dtype=np.float32)
        else:
            self.vectors = np.zeros((0, self.dim), dtype=np.float32)
        n = min(len(self.records), len(self.vectors))
        self.records = self.records[:n]
        self.vectors = self.vectors[:n]
        self._invalidate_vector_cache()

    def _save(self) -> None:
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_path.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in self.records)
        atomic_write_text(self.meta_path, content)
        np.save(self.vector_path, self.vectors.astype(np.float32, copy=False))

    def migrate_legacy_jsonl(self, legacy_path: str | Path) -> int:
        legacy = Path(legacy_path)
        if not legacy.exists():
            return 0
        texts: List[str] = []
        for line in legacy.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                d = json.loads(line)
                text = str(d.get("text") or d.get("summary") or "").strip()
                if text:
                    texts.append(text)
            except Exception:
                continue
        return self.append_texts(texts, source="legacy_jsonl") if texts else 0

    def _dedupe_key(self, text: str) -> str:
        return " ".join(text.lower().split())[:512]

    def _derive_scope(self, text: str, source: str) -> str:
        terms = split_terms(text)
        anchors = [t for t in terms if len(t) >= 4][:8]
        return f"{source}:" + ",".join(anchors) if anchors else source

    def _derive_anti_summary(self, text: str) -> str:
        low_terms = set(split_terms(text))
        warnings: List[str] = []
        if low_terms & ABSOLUTES:
            warnings.append("Nicht als absolute Wahrheit verwenden; auf aktuelle Aufgabe und Belege begrenzen.")
        if low_terms & STALE_HINTS:
            warnings.append("Frische prüfen; Erinnerung kann veraltet sein.")
        if low_terms & NEGATORS:
            warnings.append("Negationen exakt beachten; nicht positiv umdeuten.")
        if len(text) > 3000:
            warnings.append("Lange Erinnerung nur als komprimierten Zeugen nutzen, nicht vollständig in Antwort übernehmen.")
        return " ".join(warnings[:3])

    def append_texts(self, texts: Iterable[str], source: str = "upload") -> int:
        self.load()
        existing = {self._dedupe_key(r.text) for r in self.records}
        new_records: List[MemoryRecord] = []
        new_vecs: List[np.ndarray] = []
        now = time.time()
        count = 0
        base_id = len(self.records) + 1
        for text in texts:
            t = str(text).strip()
            if len(t) < 20:
                continue
            key = self._dedupe_key(t)
            if key in existing:
                continue
            g = build_crystal_from_texts([t], max_nodes=96, cycles=3, source=source)
            vec = g.vector(self.dim).astype(np.float32)
            terms = set(split_terms(t))
            importance = min(1.0, 0.35 + len(t) / 6000.0)
            trust = 0.62 if source in {"upload", "train"} else 0.48
            drift = min(1.0, 0.10 + 0.10 * bool(terms & ABSOLUTES) + 0.12 * bool(terms & STALE_HINTS))
            rec = MemoryRecord(
                id=f"m{base_id + count:07d}",
                source=source,
                text=t[:4000],
                summary=g.summary(12),
                importance=importance,
                trust=trust,
                created_at=now,
                last_access=now,
                access_count=0,
                scope=self._derive_scope(t, source),
                anti_summary=self._derive_anti_summary(t),
                state="dormant",
                drift_risk=drift,
                contradiction_load=0.0,
            )
            new_records.append(rec)
            new_vecs.append(vec)
            existing.add(key)
            count += 1
        if new_records:
            self.records.extend(new_records)
            extra = np.stack(new_vecs, axis=0)
            self.vectors = np.concatenate([self.vectors, extra], axis=0) if len(self.vectors) else extra
            self._invalidate_vector_cache()
            self.consolidate(save=False)
            self._save()
        return count

    def _normed_vectors(self) -> np.ndarray:
        if len(self.vectors) == 0:
            return self.vectors
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        return self.vectors / np.maximum(norms, 1e-8)

    def _query_vector(self, query: str) -> np.ndarray:
        g = build_crystal_from_texts([query], max_nodes=96, cycles=2, source="query")
        q = g.vector(self.dim).astype(np.float32)
        return q / max(float(np.linalg.norm(q)), 1e-8)

    def _torch_similarity_pool(self, qn: np.ndarray, pool_size: int) -> List[Tuple[int, float]] | None:
        if not self.use_accelerator_search or self.accelerator_device != "cuda" or len(self.vectors) == 0:
            return None
        try:
            arr = np.ascontiguousarray(self.vectors.astype(np.float32, copy=False))
            signature = (arr.shape, str(arr.dtype), int(arr.__array_interface__["data"][0]))
            if self._torch_normed_vectors is None or self._torch_vector_signature != signature:
                vecs = torch.as_tensor(arr, dtype=torch.float32, device=self.accelerator_device)
                norms = torch.linalg.vector_norm(vecs, dim=1, keepdim=True).clamp_min(1e-8)
                self._torch_normed_vectors = vecs / norms
                self._torch_vector_signature = signature
            q = torch.as_tensor(qn.astype(np.float32, copy=False), dtype=torch.float32, device=self.accelerator_device)
            sims = self._torch_normed_vectors @ q
            k = max(1, min(int(pool_size), int(sims.numel())))
            vals, idxs = torch.topk(sims, k=k)
            idx_list = idxs.detach().cpu().tolist()
            val_list = vals.detach().cpu().tolist()
            return [(int(i), float(v)) for i, v in zip(idx_list, val_list, strict=True)]
        except Exception:
            self._invalidate_vector_cache()
            return None

    def _similarity_pool(self, qn: np.ndarray, pool_size: int) -> List[Tuple[int, float]]:
        gpu_pool = self._torch_similarity_pool(qn, pool_size)
        if gpu_pool is not None:
            return gpu_pool
        sims = self._normed_vectors() @ qn
        pool = np.argsort(sims)[::-1][: max(1, min(int(pool_size), len(sims)))]
        return [(int(i), float(sims[int(i)])) for i in pool]

    def search(self, query: str, top_k: int = 5) -> List[MemoryRecord]:
        """Compatibility search. Returns licensed records, not raw nearest neighbors."""
        capsules, _report, records = self.licensed_search(query, top_k=top_k, return_records=True)
        return records

    def _term_overlap(self, a: str, b: str) -> float:
        ta = {t for t in split_terms(a) if len(t) > 2}
        tb = {t for t in split_terms(b) if len(t) > 2}
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / max(1, min(len(ta), len(tb)))

    def _conflict_score(self, query: str, rec: MemoryRecord) -> float:
        qterms = set(split_terms(query))
        rterms = set(split_terms(rec.text + " " + rec.summary))
        overlap = len(qterms & rterms) / max(1, min(len(qterms), len(rterms)) or 1)
        qneg = bool(qterms & NEGATORS)
        rneg = bool(rterms & NEGATORS)
        neg_conflict = 0.22 if overlap > 0.12 and qneg != rneg else 0.0
        absolute = 0.12 if rterms & ABSOLUTES and not (qterms & ABSOLUTES) else 0.0
        return min(1.0, rec.contradiction_load + neg_conflict + absolute)

    def _validity_score(self, rec: MemoryRecord, now: float) -> float:
        age_days = max(0.0, (now - rec.created_at) / 86400.0)
        age_factor = math.exp(-self.decay * age_days)
        stale_penalty = 0.15 if set(split_terms(rec.text)) & STALE_HINTS else 0.0
        quarantine_penalty = 0.55 if rec.state == "quarantined" else 0.0
        return max(0.0, min(1.0, age_factor * rec.trust - stale_penalty - quarantine_penalty))

    def _domination_score(self, rec: MemoryRecord) -> float:
        # Frequently licensed, highly important memories can become cognitive gravity wells.
        use = min(1.0, math.log1p(rec.access_count + rec.license_count) / 8.0)
        return min(1.0, 0.15 * use + 0.35 * max(0.0, rec.importance - 0.75) + 0.25 * max(0.0, rec.last_license - 0.85))

    def _warnings_for(self, rec: MemoryRecord, conflict: float, drift: float, domination: float, validity: float) -> List[str]:
        warnings: List[str] = []
        if conflict > 0.25:
            warnings.append("potenzieller Widerspruch zum aktuellen Kontext")
        if drift > 0.35:
            warnings.append("Drift-Risiko: nur begrenzt anwenden")
        if domination > 0.25:
            warnings.append("Dominanz-Risiko: aktuelle Aufgabe priorisieren")
        if validity < 0.45:
            warnings.append("Gültigkeit/Frische niedrig")
        if rec.anti_summary:
            warnings.append("Anti-Memory vorhanden")
        return warnings[:4]

    def licensed_search(self, query: str, top_k: int = 5, return_records: bool = False):
        """Return InfluenceCapsules that earned temporary permission to affect the crystal.

        Memories are first retrieved by vector similarity, but similarity alone is
        insufficient. The Memory Court applies a license formula:
        fit × validity × trust × (1-conflict) × (1-drift) × (1-domination).
        """
        self.load()
        if not self.records or len(self.vectors) == 0:
            report = MemoryCourtReport(query=query, candidates=0, allowed=0, quarantined=0, denied=0, influence_budget=self.influence_budget, used_budget=0.0, notes=["Memory leer"])
            return ([], report, []) if return_records else ([], report)
        qn = self._query_vector(query)
        now = time.time()
        pool = self._similarity_pool(qn, max(top_k * 8, top_k + 8))
        scored: List[Tuple[float, int, Dict[str, float], List[str]]] = []
        quarantined = 0
        top_rows: List[Dict[str, Any]] = []
        for i, sim in pool:
            rec = self.records[i]
            if rec.state == "dead":
                continue
            fit = max(0.0, min(1.0, float(sim)))
            term_fit = self._term_overlap(query, rec.text + " " + rec.summary)
            fit = max(fit, min(1.0, 0.55 * fit + 0.45 * term_fit))
            validity = self._validity_score(rec, now)
            conflict = self._conflict_score(query, rec)
            drift = min(1.0, rec.drift_risk + 0.18 * conflict + 0.15 * bool(set(split_terms(rec.text)) & ABSOLUTES))
            domination = self._domination_score(rec)
            license_score = fit * (0.35 + 0.65 * validity) * (0.45 + 0.55 * rec.trust) * (1.0 - 0.65 * conflict) * (1.0 - 0.55 * drift) * (1.0 - 0.45 * domination)
            license_score = max(0.0, min(1.0, license_score))
            if drift >= self.quarantine_threshold or conflict >= 0.72:
                rec.state = "quarantined"
                rec.denied_count += 1
                rec.drift_risk = max(rec.drift_risk, drift)
                quarantined += 1
            metrics = {"fit": fit, "validity": validity, "conflict": conflict, "drift": drift, "domination": domination, "license": license_score}
            warnings = self._warnings_for(rec, conflict, drift, domination, validity)
            scored.append((license_score, i, metrics, warnings))
            top_rows.append({"id": rec.id, "license": license_score, "drift": drift, "conflict": conflict, "state": rec.state})
        scored.sort(reverse=True, key=lambda x: x[0])
        allowed: List[InfluenceCapsule] = []
        records: List[MemoryRecord] = []
        used_budget = 0.0
        denied = 0
        for license_score, idx, metrics, warnings in scored:
            rec = self.records[idx]
            allowed_cost = min(0.18, 0.04 + license_score * 0.12)
            enough_budget = used_budget + allowed_cost <= self.influence_budget + 1e-9
            if license_score >= self.license_threshold and enough_budget and rec.state != "quarantined" and len(allowed) < top_k:
                statement = (rec.summary.splitlines()[0] if rec.summary else rec.text[:240]).strip()
                cap = InfluenceCapsule(
                    memory_id=rec.id,
                    source=rec.source,
                    statement=statement,
                    license_score=license_score,
                    relevance=metrics["fit"],
                    trust=rec.trust,
                    validity=metrics["validity"],
                    conflict=metrics["conflict"],
                    drift=metrics["drift"],
                    domination=metrics["domination"],
                    scope=rec.scope,
                    warnings=warnings,
                    anti_memory=rec.anti_summary,
                )
                allowed.append(cap)
                records.append(rec)
                used_budget += allowed_cost
                rec.access_count += 1
                rec.license_count += 1
                rec.last_access = now
                rec.last_license = license_score
                rec.state = "active"
            else:
                denied += 1
                rec.denied_count += 1
                rec.last_license = license_score
                if rec.denied_count >= 8 and rec.license_count == 0:
                    if metrics["drift"] > 0.45 and rec.state != "quarantined":
                        rec.state = "quarantined"
                        quarantined += 1
        notes: List[str] = []
        if denied:
            notes.append("Ähnliche Erinnerungen wurden nicht automatisch zugelassen; Memory ist Zeuge, nicht Wahrheit.")
        if used_budget >= self.influence_budget * 0.85:
            notes.append("Influence-Budget fast ausgeschöpft; neue Aufgabe bleibt priorisiert.")
        if quarantined:
            notes.append("Einträge mit hohem Drift/Konflikt wurden quarantänisiert.")
        self._save()
        report = MemoryCourtReport(query=query[:240], candidates=len(scored), allowed=len(allowed), quarantined=quarantined, denied=denied, influence_budget=self.influence_budget, used_budget=used_budget, top=top_rows[:10], notes=notes)
        return (allowed, report, records) if return_records else (allowed, report)

    def consolidate(self, save: bool = True) -> int:
        """Prune pressure and demote drift-prone low-value entries."""
        if not self.records:
            return 0
        now = time.time()
        scored: List[Tuple[float, int]] = []
        for i, r in enumerate(self.records):
            age_days = max(0.0, (now - r.created_at) / 86400.0)
            recency = math.exp(-self.decay * age_days)
            state_bonus = {"active": 0.04, "compressed": 0.03, "dormant": 0.0, "quarantined": -0.18, "dead": -1.0}.get(r.state, 0.0)
            score = (
                0.34 * r.importance
                + 0.30 * r.trust
                + 0.10 * recency
                + 0.08 * min(1.0, math.log1p(r.access_count + r.license_count) / 6.0)
                + 0.08 * max(0.0, r.last_license)
                - 0.16 * r.drift_risk
                - 0.10 * r.contradiction_load
                + state_bonus
            )
            scored.append((score, i))
        scored.sort(reverse=True)
        keep_idxs = [i for score, i in scored[: self.max_records] if score >= 0.025 and self.records[i].state != "dead"]
        removed = len(self.records) - len(keep_idxs)
        if removed > 0 or len(keep_idxs) != len(self.records):
            self.records = [self.records[i] for i in keep_idxs]
            self.vectors = self.vectors[keep_idxs] if len(self.vectors) else self.vectors
            self._invalidate_vector_cache()
            if save:
                self._save()
        return max(0, removed)

    def dream_consolidate(self, target_ratio: float = 0.55) -> Dict[str, Any]:
        """Out-of-band sleep-like consolidation.

        It does not invent external facts. It compresses duplicate pressure,
        generates anti-memory boundaries and quarantines chronic drift attractors.
        """
        self.load()
        before = len(self.records)
        if before == 0:
            return {"before": 0, "after": 0, "removed": 0, "quarantined": 0, "anti_memories_added": 0, "compressed": 0}
        anti_added = 0
        quarantined = 0
        compressed = 0
        seen: Dict[str, int] = {}
        keep = []
        for i, r in enumerate(self.records):
            key = self._dedupe_key(r.text)[:180]
            if key in seen:
                j = seen[key]
                parent = self.records[j]
                parent.importance = min(1.0, parent.importance + 0.05 * r.importance)
                parent.trust = max(parent.trust, r.trust * 0.98)
                parent.state = "compressed"
                compressed += 1
                continue
            seen[key] = i
            if not r.anti_summary:
                anti = self._derive_anti_summary(r.text)
                if anti:
                    r.anti_summary = anti
                    anti_added += 1
            if r.drift_risk > self.quarantine_threshold or (r.denied_count >= 12 and r.license_count <= 1):
                r.state = "quarantined"
                quarantined += 1
            elif r.state == "active":
                r.state = "dormant"
            keep.append(i)
        self.records = [self.records[i] for i in keep]
        self.vectors = self.vectors[keep] if len(self.vectors) else self.vectors
        self._invalidate_vector_cache()
        removed_pressure = self.consolidate(save=False)
        # Optional extra pressure if huge: keep top target_ratio by current consolidation score via max_records shrink, but never below 512.
        after = len(self.records)
        self._save()
        return {"before": before, "after": after, "removed": before - after + removed_pressure, "quarantined": quarantined, "anti_memories_added": anti_added, "compressed": compressed}

    def describe(self) -> str:
        states: Dict[str, int] = {}
        for r in self.records:
            states[r.state] = states.get(r.state, 0) + 1
        state_s = ", ".join(f"{k}={v}" for k, v in sorted(states.items())) or "leer"
        return (
            f"records={len(self.records)}; meta={self.meta_path.name}; vectors={self.vector_path.name}; "
            f"max={self.max_records}; decay={self.decay}; MIM license>={self.license_threshold}; "
            f"budget={self.influence_budget}; states: {state_s}"
        )

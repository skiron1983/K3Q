from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List


@dataclass(frozen=True)
class ByteTokenizer:
    """Tiny byte-level tokenizer. No external vocabulary, no downloads.

    ids:
    0 = PAD, 1 = BOS, 2 = EOS, 3 = UNK, 4..259 = raw bytes 0..255
    """

    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    byte_offset: int = 4

    @property
    def vocab_size(self) -> int:
        return 260

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        data = list(text.encode("utf-8", errors="replace"))
        ids = [b + self.byte_offset for b in data]
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        out = bytearray()
        for idx in ids:
            i = int(idx)
            if i >= self.byte_offset and i < self.byte_offset + 256:
                out.append(i - self.byte_offset)
            elif not skip_special:
                if i == self.pad_id:
                    out.extend(b"<pad>")
                elif i == self.bos_id:
                    out.extend(b"<bos>")
                elif i == self.eos_id:
                    out.extend(b"<eos>")
                else:
                    out.extend(b"<unk>")
        return out.decode("utf-8", errors="replace")

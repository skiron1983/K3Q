from __future__ import annotations

import asyncio
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from typing import Iterator


@contextmanager
def atomic_write_path(path: str | Path) -> Iterator[Path]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target.parent,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        yield tmp_path
        try:
            os.replace(tmp_path, target)
            tmp_path = None
        except Exception:
            tmp_path.unlink(missing_ok=True)
            tmp_path = None
            raise
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def atomic_write_text(path: str | Path, content: str, encoding: str = "utf-8") -> None:
    with atomic_write_path(path) as tmp_path:
        with tmp_path.open("w", encoding=encoding) as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())


def atomic_write_bytes(path: str | Path, content: bytes) -> None:
    """Write bytes to a path without exposing partial files.

    Args:
        path: Final target path.
        content: Bytes to persist.
    """
    with atomic_write_path(path) as tmp_path:
        with tmp_path.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())


async def atomic_write_path_async(path: str | Path, data: bytes | str) -> None:
    """Asynchronously run the full atomic write, including fsync, in a thread.

    Args:
        path: Final target path.
        data: Text or bytes to write. Text is encoded as UTF-8.
    """
    if isinstance(data, str):
        await asyncio.to_thread(atomic_write_text, path, data)
    else:
        await asyncio.to_thread(atomic_write_bytes, path, bytes(data))

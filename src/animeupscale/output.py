from __future__ import annotations

import os
import tempfile
from collections.abc import Collection, Iterator
from pathlib import Path


def _available_paths(destination: Path, reserved: Collection[Path]) -> Iterator[Path]:
    stem, _, number = destination.stem.rpartition("_")
    if stem and number.isdecimal():
        index = int(number) + 1
    else:
        stem = destination.stem
        index = 2

    candidate = destination
    while True:
        if candidate not in reserved and not os.path.lexists(candidate):
            yield candidate
        candidate = destination.with_name(f"{stem}_{index}{destination.suffix}")
        index += 1


def suggest_output(source: Path, reserved: Collection[Path] = ()) -> Path:
    destination = source.with_name(f"{source.stem}_x4.png")
    return next(_available_paths(destination, reserved))


def run_to_output(runner, source: Path, destination: Path, progress, *, cancelled=None) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".animeupscale-", suffix=".png", delete=False
    ) as temporary:
        tmp_path = Path(temporary.name)

    try:
        stats = runner.run(source, tmp_path, progress=progress)
        if cancelled is not None and cancelled():
            raise InterruptedError
        if tmp_path.stat().st_size == 0:
            raise OSError("超分未生成图像，输出文件为空。")

        candidates = _available_paths(destination, (source,))
        while True:
            output = next(candidates)
            try:
                if os.name == "nt":
                    tmp_path.rename(output)
                    tmp_path = None
                else:
                    os.link(tmp_path, output)
            except FileExistsError:
                continue
            stats["output"] = str(output)
            return stats
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

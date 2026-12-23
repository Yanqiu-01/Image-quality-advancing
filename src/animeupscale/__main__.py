from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import animeupscale


def configure_runtime() -> Path:
    if getattr(sys, "frozen", False):
        directory = Path(sys.executable).resolve().parent
        checkpoint = directory / "anime_face_x4.pth"
    else:
        directory = Path(__file__).resolve().parents[2]
        candidates = (
            directory / "models" / "anime_face_x4.pth",
            directory / "anime_face_x4.pth",
            directory.parent / "delivery" / "anime_face_20261210" / "anime_face_x4.pth",
        )
        checkpoint = next((path for path in candidates if path.is_file()), candidates[0])
    work = directory / "work"
    work.mkdir(exist_ok=True)
    for variable in ("TEMP", "TMP", "TMPDIR"):
        os.environ[variable] = str(work)
    tempfile.tempdir = str(work)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["TORCH_HOME"] = str(directory / "cache" / "torch")
    os.environ["CUDA_CACHE_PATH"] = str(directory / "cache" / "cuda")
    return checkpoint


def cli_arguments(arguments: list[str]) -> list[str] | None:
    """Treat two files dropped by Explorer as inputs, even when both are PNGs."""
    if arguments[:1] == ["--cli"]:
        return arguments[1:]
    if any(value.startswith("--") or value == "-h" for value in arguments):
        return arguments
    if len(arguments) == 2 and not os.path.lexists(arguments[1]):
        return arguments
    return None


def main() -> int:
    checkpoint = configure_runtime()
    arguments = sys.argv[1:]
    cli = cli_arguments(arguments)
    if cli is not None:
        from infer_anime_sr import main as infer

        infer([str(checkpoint), *cli])
        return 0

    from PySide6.QtGui import QFont, QIcon
    from PySide6.QtWidgets import QApplication
    from animeupscale.ui.main_window import MainWindow
    from animeupscale.ui.visuals import FONT_FAMILY, load_fonts

    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AnimeFaceUpscaler")
    app = QApplication([sys.argv[0]])
    app.setApplicationName("Anime Face Upscaler")
    load_fonts()
    font = QFont(FONT_FAMILY)
    font.setPixelSize(14)
    font.setHintingPreference(QFont.PreferNoHinting)
    font.setStyleStrategy(QFont.PreferAntialias | QFont.NoSubpixelAntialias)
    app.setFont(font)
    app.setWindowIcon(QIcon(str(Path(animeupscale.__file__).parent / "assets" / "app_icon.ico")))
    window = MainWindow(checkpoint)
    window.show()
    if arguments:
        window.add_paths([Path(value) for value in arguments])
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

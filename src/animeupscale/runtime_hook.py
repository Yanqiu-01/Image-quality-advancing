"""Set up Windows DLL lookup for the bundled Qt and PyTorch runtimes."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


def _configure_windows_dlls():
    internal = Path(sys._MEIPASS)
    pyside = internal / "PySide6"
    directories = [internal, pyside, internal / "shiboken6", internal / "torch" / "lib"]
    dll_dirs = [str(directory) for directory in directories if directory.is_dir()]
    handles = []
    for directory in dll_dirs:
        try:
            handles.append(os.add_dll_directory(directory))
        except OSError:
            pass
    os.environ["PATH"] = os.pathsep.join([*dll_dirs, os.environ.get("PATH", "")])

    # Some Windows installations do not honor the extension module's
    # directory when resolving Qt's transitive DLL imports. Preload the
    # bundled runtime in dependency order before PySide6.QtGui is imported.
    preload = [
        "MSVCP140.dll",
        "MSVCP140_1.dll",
        "MSVCP140_2.dll",
        "VCRUNTIME140.dll",
        "VCRUNTIME140_1.dll",
        "Qt6Core.dll",
        "Qt6Gui.dll",
    ]
    startup_errors: list[str] = []
    for name in preload:
        library = pyside / name
        if library.is_file():
            try:
                ctypes.WinDLL(str(library))
            except OSError as exc:
                startup_errors.append(f"{name}: {exc}")
    plugins = pyside / "plugins"
    if plugins.is_dir():
        os.environ["QT_PLUGIN_PATH"] = str(plugins)
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(plugins / "platforms")
    if startup_errors:
        try:
            work = Path(sys.executable).parent / "work"
            work.mkdir(exist_ok=True)
            (work / "animeupscale_startup.log").write_text("\n".join(startup_errors), encoding="utf-8")
        except OSError:
            pass
    return handles


if sys.platform == "win32" and hasattr(sys, "_MEIPASS"):
    # Keep the directory registrations alive for the worker's lazy torch import.
    _animeupscale_dll_handles = _configure_windows_dlls()

from pathlib import Path
from shutil import copy2, copytree

from PyInstaller.utils.hooks import collect_all

app_name = "AnimeFaceUpscaler"
project_root = Path(SPECPATH).resolve().parent
source_root = project_root / "src"
package_root = source_root / "animeupscale"
assets = package_root / "assets"
spandrel_data, spandrel_binaries, spandrel_imports = collect_all("spandrel")

a = Analysis(
    [str(package_root / "__main__.py")],
    pathex=[str(source_root)],
    hiddenimports=["infer_anime_sr", "cv2", "PIL", "psutil", "PySide6.QtSvg", *spandrel_imports],
    runtime_hooks=[str(package_root / "runtime_hook.py")],
    binaries=spandrel_binaries,
    datas=[
        (str(assets), "animeupscale/assets"),
        *spandrel_data,
    ],
    excludes=["IPython", "matplotlib", "tensorflow"],
)
excluded_icu = {"icuuc.dll", "icuuc78.dll", "icudt.dll", "icudt78.dll", "icuin.dll", "icuin78.dll"}
torch_libraries = {
    Path(source) for target, source, kind in a.binaries
    if kind == "BINARY" and Path(target).parent == Path("torch/lib")
}
a.binaries = [
    (target, source, kind) for target, source, kind in a.binaries
    if Path(target).name.lower() not in excluded_icu
    and not (Path(target).parent == Path(".") and Path(source) in torch_libraries)
]
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    exclude_binaries=True,
    name=app_name,
    icon=str(assets / "app_icon.ico"),
    console=False,
    upx=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=app_name,
)

bundle = Path(DISTPATH) / app_name
checkpoint = project_root / "models" / "anime_face_x4.pth"
copy2(checkpoint, bundle)
copy2(project_root / "LICENSE", bundle / "LICENSE.txt")
copy2(project_root / "NOTICE.md", bundle / "NOTICE.md")
copy2(Path(SPECPATH) / "使用说明.txt", bundle)
copytree(Path(SPECPATH) / "licenses", bundle / "licenses", dirs_exist_ok=True)

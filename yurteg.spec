# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_data_files, collect_submodules
from pathlib import Path

project_dir = Path(SPECPATH)
assets_dir = project_dir / "build" / "offline_assets"
llama_dir = assets_dir / "llama"
for asset in (
    llama_dir / "llama-server",
    assets_dir / "qwen" / "yurteg-v3-Q4_K_M.gguf",
    assets_dir / "minilm" / "model.safetensors",
):
    if not asset.is_file():
        raise SystemExit(f"Missing {asset}. Run python scripts/prepare_offline_assets.py first.")
binaries = [(str(path), "offline_assets/llama") for path in sorted(llama_dir.iterdir()) if path.is_file()]

# --- Data files ---
datas = [
    ("app/static", "app/static"),
    ("data", "data"),
    ("assets/icon_512.png", "assets"),
    (str(assets_dir / "qwen"), "offline_assets/qwen"),
    (str(assets_dir / "minilm"), "offline_assets/minilm"),
]
datas += collect_data_files("natasha")
datas += collect_data_files("pymorphy2")
datas += collect_data_files("pymorphy2_dicts_ru")
datas += collect_data_files("sentence_transformers")
datas += collect_data_files("pdfplumber")
datas += collect_data_files("nicegui")

# --- Hidden imports ---
hiddenimports = []
hiddenimports += collect_submodules("natasha")
hiddenimports += collect_submodules("pymorphy2")
hiddenimports += collect_submodules("sentence_transformers")
hiddenimports += collect_submodules("huggingface_hub")
hiddenimports += collect_submodules("pdfplumber")
hiddenimports += collect_submodules("nicegui")
hiddenimports += collect_submodules("webview")


a = Analysis(
    ["app/main.py"],
    pathex=[str(project_dir)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=["hooks/hook-pymorphy2_dicts_ru.py"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="YurTag",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon="assets/icon.ico",
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    name="YurTag",
)

app = BUNDLE(
    coll,
    name="YurTag.app",
    icon='assets/icon.icns',
    bundle_identifier="com.yurteg.desktop",
    info_plist={"LSMinimumSystemVersion": "14.0"},
)

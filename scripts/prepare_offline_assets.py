"""Prepare and verify the assets included in an offline desktop installation."""

import argparse
import hashlib
import os
import platform
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

RELEASE = "b5606"
RUNTIMES = {
    ("Darwin", "arm64"): ("macos-arm64", "d4a6cf2a5090445bcaf9f974a3ff03074c93cfb0d0b19adb7dc4dc31407d5860"),
    ("Darwin", "x86_64"): ("macos-x64", "e652cede41139674efcbb9ec93ffe69d2aa8804f33c965e24c7920102b4e6cad"),
    ("Linux", "x86_64"): ("ubuntu-x64", "cd595fc60c2d6015b45f2febf43612a5b5ce3bc12c10bf6992f4b3b112322c7c"),
    ("Windows", "amd64"): ("win-cpu-x64", "cd2e3fe9425abd63e79b2660fc37ffc17dd5dee13db5b745d45b196244323ffd"),
}
QWEN_REPO = "SuperPuperD/yurteg-1.5b-v3-gguf"
QWEN_REVISION = "82ed5599c175d238f13af59330ec05901b1bf4dd"
QWEN_FILES = {
    "README.md": "e0f372bf8f97e3cb83924b9d0abd8075ed75551ab731bec722876f1f99d7038a",
    "yurteg-v3-Q4_K_M.gguf": "3e8613c57affa6210dec173809add3b4ab0e23235c95c0ef5f206fd305933f05",
}
MINILM_REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MINILM_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
MINILM_FILES = {
    "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
    "README.md": "1e98ea05b0de579fcaad3d625b62ea55647142ed674d5f5ebf1440e4bbbb6f23",
    "config.json": "6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",
    "config_sentence_transformers.json": "b8c64b5cece00d8424b4896ea75b512b6008576088497609dfeb6bd63e6d36b8",
    "modules.json": "8f4b264b80206c830bebbdcae377e137925650a433b689343a63bdc9b3145460",
    "sentence_bert_config.json": "70f4448f31320443fe3557cacea5abf2dcc4915dda8c80646bec9f3bb0aa5a1f",
    "special_tokens_map.json": "378eb3bf733eb16e65792d7e3fda5b8a4631387ca04d2015199c4d4f22ae554d",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
    "tokenizer_config.json": "5036ea374ffedd706e3bef33e2e0d6953cb868ef8a490e76e32ba0faa37a6b9b",
    "model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url: str, dest: Path, expected_digest: str) -> None:
    if dest.is_file() and sha256(dest) == expected_digest:
        return
    print(f"Downloading {dest.name}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / dest.name
        request = urllib.request.Request(url, headers={"User-Agent": "YurTeg asset preparation"})
        with urllib.request.urlopen(request, timeout=90) as response, staged.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if sha256(staged) != expected_digest:
            raise RuntimeError(f"Incorrect SHA-256 for {dest.name}")
        os.replace(staged, dest)


def prepare_runtime(output: Path, system: str, machine: str) -> None:
    if system == "Windows" and machine == "x86_64":
        machine = "amd64"
    runtime = RUNTIMES.get((system, machine))
    if runtime is None:
        raise RuntimeError(f"No offline llama-server build for {system}/{machine}")
    archive_variant, digest = runtime
    archive_name = f"llama-{RELEASE}-bin-{archive_variant}.zip"
    binary_name = "llama-server.exe" if system == "Windows" else "llama-server"
    dest = output / "llama"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        archive = work / archive_name
        download(f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{archive_name}", archive, digest)
        with zipfile.ZipFile(archive) as source:
            names = [entry for entry in source.namelist() if not entry.endswith("/")]
            binary = next((name for name in names if PurePosixPath(name).name == binary_name), None)
            if binary is None:
                raise RuntimeError(f"Missing {binary_name} in verified archive")
            directory = PurePosixPath(binary).parent
            for name in names:
                member = PurePosixPath(name)
                is_library = member.suffix.lower() in {".dylib", ".dll"} or ".so" in member.suffixes
                if member.parent == directory and (name == binary or is_library):
                    target = work / member.name
                    with source.open(name) as stream, target.open("wb") as target_stream:
                        shutil.copyfileobj(stream, target_stream)
                    if system != "Windows":
                        target.chmod(0o755)
        dest.mkdir(exist_ok=True)
        for path in work.iterdir():
            if path != archive:
                os.replace(path, dest / path.name)


def prepare_model(repo: str, revision: str, files: dict[str, str], output: Path) -> None:
    for name, digest in files.items():
        download(f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true", output / name, digest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/offline_assets"))
    args = parser.parse_args()
    prepare_runtime(args.output, platform.system(), platform.machine().lower())
    prepare_model(QWEN_REPO, QWEN_REVISION, QWEN_FILES, args.output / "qwen")
    prepare_model(MINILM_REPO, MINILM_REVISION, MINILM_FILES, args.output / "minilm")
    print(f"Offline assets ready in {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()

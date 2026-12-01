#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
    echo "Usage: bash scripts/verify_dmg.sh path/to/YurTag.dmg" >&2
    exit 2
fi

scratch=$(mktemp -d "${TMPDIR:-/tmp}/yurteg-dmg-check.XXXXXX")
mountpoint="$scratch/volume"
mounted=false
cleanup() {
    if [[ "$mounted" == true ]]; then
        hdiutil detach "$mountpoint" || return 1
    fi
    rm -rf -- "$scratch"
}
trap cleanup EXIT

mkdir "$mountpoint"
hdiutil attach "$1" -readonly -nobrowse -mountpoint "$mountpoint"
mounted=true

installed_app="$scratch/YurTag.app"
ditto "$mountpoint/YurTag.app" "$installed_app"
codesign --verify --deep --strict "$installed_app"
"$installed_app/Contents/Resources/offline_assets/llama/llama-server" --version
HF_HOME="$scratch/huggingface-cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$installed_app/Contents/MacOS/YurTag" --verify-offline-install

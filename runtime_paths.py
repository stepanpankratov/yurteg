"""Helpers for resolving bundled resources in source and frozen builds."""

from __future__ import annotations

import sys
from pathlib import Path


def get_bundle_root() -> Path:
    """Return the base directory that contains bundled app resources."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_resource_path(*parts: str) -> Path:
    """Return an absolute path to a bundled resource."""
    return get_bundle_root().joinpath(*parts)


def find_offline_asset(*parts: str, data_dir: Path | None = None) -> Path | None:
    """Find an asset bundled with the app or prepared locally."""
    bundle = get_bundle_root()
    prepared = bundle if getattr(sys, "frozen", False) else bundle / "build"
    user_data = data_dir if data_dir is not None else Path.home() / ".yurteg"
    for base in (prepared, user_data):
        candidate = base.joinpath("offline_assets", *parts)
        if candidate.is_file():
            return candidate
    return None

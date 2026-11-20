"""Fetch only requested, size-capped public assets and verify every downloaded byte."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.multimodal.assets import ASSET_ROOT, asset_lock, verify_file

DOWNLOAD_CAP = 1_000_000_000


def fetch(root: Path, asset: dict, name: str, *, dataset: bool) -> None:
    identity = asset["files"][name]
    path = root / asset["directory"] / name
    if path.exists():
        verify_file(path, identity)
        print(f"verified {path} ({identity['bytes']} bytes)", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    remote_path = f"data/{name}" if dataset else name
    url = identity.get("url") or (
        f"https://huggingface.co/{asset['repository']}/resolve/"
        f"{asset['revision']}/{remote_path}?download=true"
    )
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        print(f"fetch {path} ({identity['bytes']} bytes)", flush=True)
        subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "2",
                "--retry-all-errors",
                "--connect-timeout",
                "20",
                "--max-time",
                "1200",
                "--max-filesize",
                str(identity["bytes"]),
                "--output",
                str(temporary),
                url,
            ],
            check=True,
        )
        verify_file(temporary, identity)
        temporary.replace(path)
        print(f"verified {path}", flush=True)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="+", choices=("clip", "blip", "validation", "test"))
    parser.add_argument("--asset-root", type=Path, default=ASSET_ROOT)
    args = parser.parse_args()
    lock = asset_lock()
    for key in ("clip", "blip", "flickr8k"):
        asset = lock[key]
        if sum(value["bytes"] for value in asset["files"].values()) > DOWNLOAD_CAP:
            parser.error(f"{key} exceeds the fixed per-asset cap")
    for key in dict.fromkeys(args.assets):
        if key in ("clip", "blip"):
            for name in lock[key]["files"]:
                fetch(args.asset_root, lock[key], name, dataset=False)
        else:
            dataset = lock["flickr8k"]
            names = [name for name in dataset["files"] if name.startswith(f"{key}-")]
            for name in ["Flickr8k_text.zip", *names]:
                fetch(args.asset_root, dataset, name, dataset=True)


if __name__ == "__main__":
    main()

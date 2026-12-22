"""Fetch only the pinned UCI archives while checking their original fingerprints."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(entry):
    target = ROOT / entry["path"]
    if target.exists():
        if sha(target) != entry["sha256"]:
            raise ValueError(f"Existing file differs from the pinned archive: {entry['path']}")
        print(f"Verified {entry['name']}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".download", delete=False) as out:
        temporary = Path(out.name)
        try:
            remote = urlopen(entry["url"], timeout=90)
            with remote:
                while chunk := remote.read(1024 * 1024):
                    out.write(chunk)
        except BaseException:
            out.close()
            temporary.unlink()
            raise
    try:
        if sha(temporary) != entry["sha256"]:
            raise ValueError(f"Publisher download differs from the pinned archive: {entry['name']}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Downloaded and verified {entry['name']}", flush=True)


if __name__ == "__main__":
    sources = json.loads((ROOT / "data_sources.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", metavar="DATASET")
    names = set(parser.parse_args().datasets)
    if names - {item["name"] for item in sources}:
        parser.error("Unknown dataset; see data_sources.json")
    for item in sources:
        if not names or item["name"] in names:
            fetch(item)

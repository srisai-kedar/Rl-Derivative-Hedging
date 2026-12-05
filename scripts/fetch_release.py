"""Download the release artifacts and verify them against release/MANIFEST.json.

Usage::

    python scripts/fetch_release.py            # version from the manifest
    python scripts/fetch_release.py --tarball path/to/local.tar.gz

The tarball's SHA-256 and every extracted file's SHA-256 must match the
committed manifest; nothing is written unless all of them do. Only paths
listed in the manifest are extracted, so the archive cannot write elsewhere.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "srisai-kedar/Rl-Derivative-Hedging"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as resp:  # noqa: S310 (fixed https URL)
        return resp.read()


def verify_and_extract(blob: bytes, manifest: dict, root: Path) -> int:
    if _sha(blob) != manifest["asset_sha256"]:
        raise ValueError("Tarball SHA-256 does not match release/MANIFEST.json")
    expected = manifest["files"]
    contents: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for member in tar.getmembers():
            if member.name not in expected:
                raise ValueError(f"Unexpected file in archive: {member.name}")
            if not member.isfile():
                raise ValueError(f"Non-regular entry in archive: {member.name}")
            f = tar.extractfile(member)
            assert f is not None
            contents[member.name] = f.read()
    missing = set(expected) - set(contents)
    if missing:
        raise ValueError(f"Archive is missing {sorted(missing)}")
    for name, data in contents.items():
        if _sha(data) != expected[name]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}")
    for name, data in contents.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return len(contents)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(ROOT / "release" / "MANIFEST.json"))
    ap.add_argument("--tarball", help="use a local tarball instead of downloading")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.tarball:
        blob = Path(args.tarball).read_bytes()
    else:
        url = (
            f"https://github.com/{REPO}/releases/download/"
            f"{manifest['version']}/{manifest['asset']}"
        )
        print(f"Downloading {url}")
        blob = fetch(url)
    n = verify_and_extract(blob, manifest, Path(args.root))
    print(f"Verified and extracted {n} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

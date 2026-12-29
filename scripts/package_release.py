"""Package trained checkpoints and headline results for a GitHub release.

Usage::

    python scripts/package_release.py --version v1.0.0

Writes ``dist/rl-hedging-artifacts-<version>.tar.gz`` (deterministic: sorted
entries, zeroed mtimes and owners) and ``release/MANIFEST.json``, which lists
every packaged file with its size and SHA-256. Commit the manifest and upload
the tarball as a release asset; ``scripts/fetch_release.py`` downloads it and
checks every file against the committed manifest before extracting.

Also refreshes ``reference_results/``: the small summary tables that
``scripts/verify_results.py`` compares a fresh ``make reproduce`` against.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Trained artifacts that are expensive to regenerate.
CHECKPOINT_GLOBS = [
    "checkpoints/sac_*/best_model.zip",
    "checkpoints/sac_*/best_vecnorm.pkl",
    "checkpoints/sac_*/run_manifest.json",
    "results/frontier/*.pt",
    "results/frontier/*.pt.json",
    "results/model_hedging/*/*.pt",
    "results/model_hedging/*/*.pt.json",
    "results/real_data/*.pt",
    "results/real_data/*.pt.json",
]

# Small summary tables: shipped in the tarball and copied to reference_results/.
REFERENCE_FILES = [
    "results/p0_eval_1000/metrics.json",
    "results/p0_eval_1000/robustness.csv",
    "results/frontier/frontier.csv",
    "results/frontier/paired_ci.csv",
    "results/model_hedging/summary.csv",
    "results/model_hedging/heston/paired_ci.csv",
    "results/model_hedging/heston/seeds.csv",
    "results/model_hedging/heston/tuning.csv",
    "results/model_hedging/merton/paired_ci.csv",
    "results/model_hedging/merton/seeds.csv",
    "results/model_hedging/merton/tuning.csv",
    "results/real_data/summary.csv",
    "results/real_data/paired_ci.csv",
    "results/real_data/cvar_99.csv",
    "results/real_data/seeds.csv",
    "results/real_data/tuning.csv",
    "results/robustness_tests/tests.csv",
    "results/robustness_tests/counts.csv",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(root: Path) -> list[Path]:
    files: set[Path] = set()
    for pattern in CHECKPOINT_GLOBS:
        files.update(p for p in root.glob(pattern) if p.is_file())
    for rel in REFERENCE_FILES:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing reference file {rel}; run make reproduce")
        files.add(p)
    if not any("checkpoints" in p.parts for p in files):
        raise FileNotFoundError("No SAC checkpoints found under checkpoints/")
    return sorted(files)


def build_tarball(root: Path, files: list[Path], out: Path) -> None:
    """Deterministic tar.gz: same inputs give byte-identical output."""
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in files:
            info = tar.gettarinfo(str(path), arcname=path.relative_to(root).as_posix())
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            with path.open("rb") as f:
                tar.addfile(info, f)
    with (
        out.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
    ):
        gz.write(buf.getvalue())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", required=True, help="release tag, e.g. v1.0.0")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--dist", default="dist")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    files = collect(root)
    name = f"rl-hedging-artifacts-{args.version}.tar.gz"
    tarball = root / args.dist / name
    build_tarball(root, files, tarball)

    manifest = {
        "version": args.version,
        "asset": name,
        "asset_sha256": sha256(tarball),
        "files": {
            p.relative_to(root).as_posix(): {
                "sha256": sha256(p),
                "bytes": p.stat().st_size,
            }
            for p in files
        },
    }
    (root / "release").mkdir(exist_ok=True)
    (root / "release" / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    ref = root / "reference_results"
    for rel in REFERENCE_FILES:
        dest = ref / Path(rel).relative_to("results")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, dest)

    size = tarball.stat().st_size / 1e6
    print(f"{tarball} ({size:.1f} MB, {len(files)} files)")
    print(f"sha256 {manifest['asset_sha256']}")


if __name__ == "__main__":
    main()

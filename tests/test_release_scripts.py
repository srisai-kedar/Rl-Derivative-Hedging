"""Release packaging, verified fetch and result verification round trip."""

from __future__ import annotations

import importlib.util
import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package = _load("scripts/package_release.py", "package_release")
fetch = _load("scripts/fetch_release.py", "fetch_release")
verify = _load("scripts/verify_results.py", "verify_results")


@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "checkpoints" / "sac_p0_x").mkdir(parents=True)
    for name in ("best_model.zip", "best_vecnorm.pkl", "run_manifest.json"):
        (root / "checkpoints" / "sac_p0_x" / name).write_bytes(name.encode())
    (root / "checkpoints" / "sac_p0_x" / "model_100_steps.zip").write_bytes(b"skip")
    for rel in package.REFERENCE_FILES:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".json":
            p.write_text(json.dumps({"rl_agent": {"std_pnl": 1.0, "p_value": 0.1}}))
        else:
            pd.DataFrame({"agent_type": ["a", "b"], "x": [1.0, 2.0]}).to_csv(
                p, index=False
            )
    return root


def _package(root: Path, version: str = "v0.0.1") -> tuple[Path, dict]:
    files = package.collect(root)
    tarball = root / "dist" / f"art-{version}.tar.gz"
    package.build_tarball(root, files, tarball)
    manifest = {
        "version": version,
        "asset": tarball.name,
        "asset_sha256": package.sha256(tarball),
        "files": {
            p.relative_to(root).as_posix(): {"sha256": package.sha256(p)} for p in files
        },
    }
    return tarball, manifest


def test_package_is_deterministic_and_selective(fake_root: Path):
    tarball, manifest = _package(fake_root)
    first = tarball.read_bytes()
    _package(fake_root)
    assert tarball.read_bytes() == first
    names = set(manifest["files"])
    assert "checkpoints/sac_p0_x/best_model.zip" in names
    assert "checkpoints/sac_p0_x/model_100_steps.zip" not in names
    with tarfile.open(tarball) as tar:
        assert all(m.mtime == 0 and m.uid == 0 for m in tar.getmembers())


def test_package_requires_reference_files(fake_root: Path):
    (fake_root / package.REFERENCE_FILES[0]).unlink()
    with pytest.raises(FileNotFoundError):
        package.collect(fake_root)


def test_fetch_verifies_and_extracts(fake_root: Path, tmp_path: Path):
    tarball, manifest = _package(fake_root)
    dest = tmp_path / "clone"
    n = fetch.verify_and_extract(tarball.read_bytes(), manifest, dest)
    assert n == len(manifest["files"])
    assert (
        dest / "checkpoints/sac_p0_x/best_model.zip"
    ).read_bytes() == b"best_model.zip"


def test_committed_tarball_matches_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("sys.argv", ["fetch_release.py", "--root", str(tmp_path)])
    assert fetch.main() == 0
    assert list(tmp_path.glob("checkpoints/sac_p0_*/best_model.zip"))


def test_fetch_rejects_tampering(fake_root: Path, tmp_path: Path):
    tarball, manifest = _package(fake_root)
    blob = tarball.read_bytes()
    with pytest.raises(ValueError, match="Tarball"):
        fetch.verify_and_extract(blob + b"x", manifest, tmp_path / "a")
    bad = {**manifest, "files": dict(manifest["files"])}
    first = next(iter(bad["files"]))
    bad["files"][first] = {"sha256": "0" * 64}
    with pytest.raises(ValueError, match="mismatch"):
        fetch.verify_and_extract(blob, bad, tmp_path / "b")
    assert not (tmp_path / "b").exists()
    fewer = {**manifest, "files": {first: manifest["files"][first]}}
    with pytest.raises(ValueError, match="Unexpected"):
        fetch.verify_and_extract(blob, fewer, tmp_path / "c")


def test_verify_results(tmp_path: Path):
    ref, new = tmp_path / "ref", tmp_path / "new"
    for d in (ref, new):
        d.mkdir()
    pd.DataFrame(
        {"agent": ["a"], "x": [1.0], "p": [0.01], "verdict": ["better"]}
    ).to_csv(ref / "t.csv", index=False)
    (ref / "m.json").write_text(json.dumps({"a": {"v": 1.0, "p_value": 0.2}}))
    pd.DataFrame(
        {"agent": ["a"], "x": [1.03], "p": [0.5], "verdict": ["better"]}
    ).to_csv(new / "t.csv", index=False)
    (new / "m.json").write_text(json.dumps({"a": {"v": 1.01, "p_value": 0.9}}))
    assert verify.verify(new, ref, rtol=0.05, atol=0.0) == []
    errors = verify.verify(new, ref, rtol=0.01, atol=0.0)
    assert any("x" in e for e in errors)
    pd.DataFrame({"agent": ["a"], "x": [1.0], "p": [0.5], "verdict": ["n.s."]}).to_csv(
        new / "t.csv", index=False
    )
    assert any("verdict" in e for e in verify.verify(new, ref, 0.05, 0.02))
    (new / "m.json").unlink()
    assert any("missing" in e for e in verify.verify(new, ref, 0.05, 0.02))
    assert verify.verify(new, tmp_path / "empty", 0.05, 0.02)

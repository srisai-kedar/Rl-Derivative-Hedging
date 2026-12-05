"""Compare freshly reproduced results with the committed reference tables.

Usage::

    python scripts/verify_results.py [--results results] [--rtol 0.05 --atol 0.02]

Every file under ``reference_results/`` is matched with the same path under
``--results``. Numeric cells must agree within ``atol + rtol * |reference|``;
text cells (policy names, Holm verdicts) must match exactly. p-value columns
are skipped: they are derived from the compared statistics and swing a lot
near zero. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _is_p_column(name: str) -> bool:
    return name == "p" or name.startswith("p_")


def _close(a: float, b: float, rtol: float, atol: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= atol + rtol * abs(b)


def compare_csv(new: Path, ref: Path, rtol: float, atol: float) -> list[str]:
    a, b = pd.read_csv(new), pd.read_csv(ref)
    if list(a.columns) != list(b.columns):
        return [f"{ref.name}: columns differ {list(a.columns)} vs {list(b.columns)}"]
    if len(a) != len(b):
        return [f"{ref.name}: {len(a)} rows vs {len(b)} expected"]
    errors = []
    for col in b.columns:
        if _is_p_column(col):
            continue
        if pd.api.types.is_numeric_dtype(b[col]) and not pd.api.types.is_bool_dtype(
            b[col]
        ):
            for i, (x, y) in enumerate(
                zip(a[col].astype(float), b[col].astype(float), strict=True)
            ):
                if not _close(x, y, rtol, atol):
                    errors.append(f"{ref.name} row {i} {col}: {x:.6g} vs {y:.6g}")
        else:
            bad = np.flatnonzero(
                a[col].astype(str).to_numpy() != b[col].astype(str).to_numpy()
            )
            errors.extend(
                f"{ref.name} row {i} {col}: {a[col].iloc[i]!r} vs {b[col].iloc[i]!r}"
                for i in bad
            )
    return errors


def _walk(x: object, y: object, path: str, rtol: float, atol: float) -> list[str]:
    if isinstance(y, dict):
        if not isinstance(x, dict):
            return [f"{path}: expected an object"]
        errs = []
        for k, v in y.items():
            if _is_p_column(k) or k == "p_value":
                continue
            if k not in x:
                errs.append(f"{path}.{k}: missing")
            else:
                errs.extend(_walk(x[k], v, f"{path}.{k}", rtol, atol))
        return errs
    if isinstance(y, (int, float)) and not isinstance(y, bool):
        if not isinstance(x, (int, float)) or not _close(
            float(x), float(y), rtol, atol
        ):
            return [f"{path}: {x} vs {y}"]
        return []
    return [] if x == y else [f"{path}: {x!r} vs {y!r}"]


def compare_json(new: Path, ref: Path, rtol: float, atol: float) -> list[str]:
    a = json.loads(new.read_text(encoding="utf-8"))
    b = json.loads(ref.read_text(encoding="utf-8"))
    return _walk(a, b, ref.name, rtol, atol)


def verify(results: Path, reference: Path, rtol: float, atol: float) -> list[str]:
    errors: list[str] = []
    refs = sorted(p for p in reference.rglob("*") if p.is_file())
    if not refs:
        return [f"No reference files under {reference}"]
    for ref in refs:
        new = results / ref.relative_to(reference)
        if not new.is_file():
            errors.append(f"missing {new}")
        elif ref.suffix == ".csv":
            errors.extend(compare_csv(new, ref, rtol, atol))
        elif ref.suffix == ".json":
            errors.extend(compare_json(new, ref, rtol, atol))
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--reference", default=str(ROOT / "reference_results"))
    ap.add_argument("--rtol", type=float, default=0.05)
    ap.add_argument("--atol", type=float, default=0.02)
    args = ap.parse_args()
    errors = verify(Path(args.results), Path(args.reference), args.rtol, args.atol)
    for e in errors[:50]:
        print("MISMATCH", e)
    if len(errors) > 50:
        print(f"... and {len(errors) - 50} more")
    print("OK: results match reference" if not errors else f"{len(errors)} mismatches")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

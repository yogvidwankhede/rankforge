"""Compare a rerun's results folder with the committed one.

    python -m rankforge.compare path/to/rerun/results nfcorpus fiqa --out results/reproduction.json

Per-query test scores, dev tables, training histories and ANN recall are compared. Timings
are not. A score "moves" if it differs by more than TOLERANCE.
"""
import argparse
import json
import statistics
from pathlib import Path

from .config import RESULTS

TOLERANCE = 1e-9
TIMINGS = ("p50_ms", "p95_ms", "build_s")


def leaves(value, path=()):
    """Every number or string in a nested structure, keyed by its path."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in ("environment", *TIMINGS):
                yield from leaves(item, (*path, key))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from leaves(item, (*path, str(i)))
    else:
        yield "/".join(path), value


def differences(old, new):
    """Count compared leaves and describe those that differ."""
    a, b = dict(leaves(old)), dict(leaves(new))
    changed, largest = 0, 0.0
    for key in a.keys() | b.keys():
        x, y = a.get(key), b.get(key)
        numbers = isinstance(x, (int, float)) and isinstance(y, (int, float))
        if numbers and abs(x - y) > TOLERANCE:
            largest = max(largest, abs(x - y))
            changed += 1
        elif not numbers and x != y:
            changed += 1
    return {"values": len(a.keys() | b.keys()), "differ": changed, "largest_difference": largest}


def mean_changes(old, new):
    """Test metrics whose mean over queries differs, per system."""
    rows = []
    for system, metrics in old["systems"].items():
        for metric, values in metrics.items():
            before = statistics.mean(values)
            after = statistics.mean(new["systems"][system][metric])
            if abs(before - after) > TOLERANCE:
                rows.append({"system": system, "metric": metric,
                             "published": before, "rerun": after})
    return rows


def compare(published, rerun, datasets):
    out = {}
    for name in datasets:
        entry = {}
        for kind in ("train", "dev", "test", "ann"):
            path = Path(kind) / f"{name}.json"
            if not (published / path).exists():
                continue
            if not (rerun / path).exists():
                entry[kind] = "missing from rerun"
                continue
            old, new = (json.loads((root / path).read_text()) for root in (published, rerun))
            entry[kind] = differences(old, new)
            if kind == "test":
                entry["changed_means"] = mean_changes(old, new)
                entry["commits"] = [old["environment"]["commit"], new["environment"]["commit"]]
        out[name] = entry
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("rerun", type=Path)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(compare(RESULTS, args.rerun, args.datasets), indent=1) + "\n"
    if args.out:
        args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()

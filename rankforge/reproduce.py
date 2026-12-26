"""Run the whole study: train, dev, select, test, ANN curves, analysis, tables.

    python -m rankforge.reproduce                      # everything
    python -m rankforge.reproduce --datasets scifact   # one dataset
    python -m rankforge.reproduce --dry-run            # print the stages

Each stage is its own process, so memory is released between stages. Selection pools the
dev tables of every dataset with a dev split, so a subset run can choose differently for
the datasets that have none.
"""
import argparse
import subprocess
import sys

from .data import DATASETS


def stages(datasets, ann_dataset="trec-covid"):
    trainable = [d for d in datasets if DATASETS[d]["train"]]
    out = [["run", "train", d] for d in trainable]
    out += [["run", "dev", d] for d in trainable]
    out += [["run", "select"]] if trainable else []
    out += [["run", "test", d] for d in datasets]
    out += [["analyze", d] for d in datasets]
    out += [["ann_bench", ann_dataset]] if ann_dataset in datasets else []
    return out + [["report"], ["figures"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for module, *rest in stages(args.datasets):
        command = [sys.executable, "-m", f"rankforge.{module}", *rest]
        print(" ".join(["python", "-m", f"rankforge.{module}", *rest]), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

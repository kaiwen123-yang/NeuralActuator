"""Pinned inputs shared by the three CPU-only baseline checks."""
from pathlib import Path
import csv
import hashlib
import json
import subprocess

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / "reports" / "phase1"
REV = "3926da3d8631fbe7d7f42ac6f6d116608a001d03"


def check(valid, why):
    if not valid:
        raise ValueError(why)


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def tsv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: "NA" if v is None else v for k, v in row.items()})


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


class Pinned:
    """The source, checkpoints, CSVs and R1 NPZ files are never rewritten."""
    def __init__(self, src):
        self.src = Path(src).resolve(strict=True)
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.src, text=True).strip()
        check(rev == REV, "wrong author commit")
        subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "."],
                       cwd=self.src, check=True)
        self.blobs = {p: h for h, p in map(str.split, (ROOT / "csv_git_blobs.txt").read_text().splitlines())}
        self.artifacts = {(r["group"], r["task"]): r for r in tsv(PHASE / "r1/artifacts.tsv")}
        self.files = {}

    def path(self, rel, expected=None):
        path = self.src / rel
        h = sha(path)
        if expected is not None:
            check(h == expected, f"SHA-256 mismatch {rel}")
        if rel.endswith(".csv"):
            b = path.read_bytes()
            check(hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == self.blobs[rel],
                  f"git blob mismatch {rel}")
        self.files[rel] = h
        return path

    def cfg(self, group):
        return yaml.safe_load(self.path(f"configs/{group}.yaml").read_text())

    def r1(self, group, task, rel):
        row = self.artifacts[group, task]
        check(rel == row["source"], f"wrong input {task}")
        path = self.path(f"outputs/{group}_rollouts/{task}_rollout.npz", row["rollout_sha256"])
        with np.load(path, allow_pickle=False) as f:
            arrays = dict(f)
        check(all(len(a) == int(row["n"]) and np.isfinite(a).all() for a in arrays.values()),
              f"invalid R1 data {task}")
        return arrays

    def new(self, dest):
        out = Path(dest).resolve()
        check(not out.is_relative_to(self.src), "output inside author source")
        out.mkdir(parents=True, exist_ok=False)
        return out

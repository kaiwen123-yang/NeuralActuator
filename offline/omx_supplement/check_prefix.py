"""Offline controls for the public OMX split. Python 3.10+, standard library, stdout JSON.
Pass the path ending in upstream/NeuralActuator (the folder containing data/).
No training, GPU, ROS, network, CAN or file writes. Uses one observation per CSV.
"""
import argparse
import csv
import hashlib
import json
import math
from itertools import islice
from pathlib import Path

REV = "3926da3d8631fbe7d7f42ac6f6d116608a001d03"
SPLITS = {"train": 8, "validation": 1, "test": 1}
FEATURES = ["goal_pos", "temp", "pos", "current", "volts", "vel"]


def records(base, family):
    if family == "force_sensor":
        groups = [(f"force_{a}_{s}{suffix}", f"{a}_{s}", label)
                  for a in "xyz" for s in ["minus", "plus"]
                  for suffix, label in [("", "contact_file"), ("_ref", "reference_file")]]
    else:
        groups = [("pick_place_no_force", "pick", "0")] + [
            (f"pick_place_object_{g}g", "pick", str(g)) for g in [200, 300, 400, 500]]
    for task, direction, label in groups:
        for split, count in SPLITS.items():
            for i in range(1, count+1):
                path = base/"data"/family/task/split/f"{i:03d}.csv"
                with path.open(encoding="utf-8-sig", newline="") as src:
                    rows = list(islice(csv.DictReader(src), 9))
                if len(rows) != 9:
                    raise ValueError(f"Expected 9 frames in {path}")
                if family == "weight" and any(float(r["force_z"]) not in (-999, 0) for r in rows):
                    raise ValueError(f"Prefix includes a nominal load in {path}")
                fields = {k: tuple(float(r[f"{k}{j}"]) for r in rows for j in range(1, 6))
                          for k in FEATURES}
                if not all(math.isfinite(v) for vs in fields.values() for v in vs):
                    raise ValueError(f"Nonfinite features in {path}")
                yield dict(path=path.relative_to(base).as_posix(), direction=direction,
                           label=label, split=split, fields=fields)


def compare(data, field, hold_direction=False):
    out = {}
    for split in ["validation", "test"]:
        cases = []
        for sample in data:
            if sample["split"] != split:
                continue
            # Direction filtering is applied only for the leave-one-signed-direction-out diagnostic.
            available = (d for d in data if d["split"] == "train"
                         and (not hold_direction or d["direction"] != sample["direction"]))
            ranked = sorted((math.dist(sample["fields"][field], d["fields"][field]),
                             d["label"], d["path"]) for d in available)
            tied = [r for r in ranked if r[0] - ranked[0][0] <= 1e-8]
            labels = sorted({r[1] for r in tied})
            choice = labels[0] if len(labels) == 1 else None
            cases.append(dict(file=sample["path"], truth=sample["label"], prediction=choice,
                              nearest_distance=round(ranked[0][0], 9), nearest_classes=labels,
                              correct=choice == sample["label"]))
        out[split] = dict(n=len(cases), correct=sum(x["correct"] for x in cases),
                          ambiguous=sum(x["prediction"] is None for x in cases), cases=cases)
    return out


def quiet_check(base):
    file = base/"data/weight/pick_place_object_500g/test/001.csv"
    raw = file.read_bytes()
    blob = hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if blob != "50895028548e6a28baafc0da9099198aa6125c07":
        raise ValueError("500 g source differs from the pinned CSV, check line endings or version.")
    with file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))[:-1]
    on = [float(r["force_z"]) not in (0, -999) for r in rows]
    mask = [flag and max(abs(float(row[f"vel{k}"])) for k in range(1, 5)) < .05
            for flag, row in zip(on, rows)]
    quiet = [i for i in range(5, len(rows)-5) if all(mask[i-5:i+6])]
    def event(i):
        return dict(row=i+1, **{key: float(rows[i][key]) for key in
                    ["timestamp", "force_z", "aperture", "current5", "current3"]})
    # 336 comes from the native R1 transitions.tsv, not an independent sensor observation.
    return dict(csv_git_blob=blob, n=len(rows), tagged=sum(on), quiet_frames=len(quiet),
                first_nominal=event(on.index(True)), quiet_first=event(quiet[0]),
                quiet_last=event(quiet[-1]), at_recorded_gate=event(335),
                quiet_before_recorded_gate=sum(i+1 < 336 for i in quiet),
                all_quiet_contiguous=quiet==list(range(quiet[0],quiet[-1]+1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    base = parser.parse_args().source
    result = dict(expected_revision=REV, method="1-NN, 9x5 raw values, Euclidean distance, no scaling",
                  tie="Different nearest labels within 1e-8 distance count as ambiguous and not correct")
    for family in ["force_sensor", "weight"]:
        data = list(records(base, family))
        table = {k: compare(data, k) for k in FEATURES}
        if family == "force_sensor":
            table["temp_exclude_same_direction"] = compare(data, "temp", True)
        result[family] = {"files": len(data), "experiments": table}
    result["pick_500g"] = quiet_check(base)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

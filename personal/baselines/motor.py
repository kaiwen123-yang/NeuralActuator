"""Table XI. Run the author's main exactly once and retain its window decisions."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, roc_auc_score
from common import Pinned, PHASE, REV, sha, check, write_json, write_tsv


PAPER = {
    "threshold": (58.6, 0.0, 0.0, 0.45),
    "svm": (59.9, 52.6, 31.7, 0.62),
    "random_forest": (67.1, 62.3, 52.4, 0.72),
    "ours": (91.0, 84.5, 96.2, 0.95),
}


def official(inputs, out):
    """Observe the returning frame only. No changes to the estimator or RNG."""
    sys.path.insert(0, str(inputs.src))
    import eval_motor_condition_baselines as baseline
    check(Path(baseline.__file__).resolve() == inputs.path("eval_motor_condition_baselines.py"), "wrong script")
    state = {}
    keys = ("train_datasets", "test_datasets", "train_currents", "test_currents",
            "threshold", "preds", "svm_preds", "svm_probs", "rf_preds", "rf_probs",
            "X_train", "X_test", "y_train", "y_test", "scaler", "feature_names")

    def observe(frame, event, arg):
        if frame.f_code is baseline.main.__code__:
            frame.f_trace_lines = False
            if event == "return" and set(keys) <= frame.f_locals.keys():
                state.update({k: frame.f_locals[k] for k in keys})
            return observe

    cwd, argv, trace = Path.cwd(), sys.argv, sys.gettrace()
    args = ["eval_motor_condition_baselines.py", "--ours_json", "outputs/motor_condition_eval.json",
            "--window_size", "64", "--output", str(out / "official.json")]
    try:
        os.chdir(inputs.src)
        sys.argv = args
        with (out / "author.txt").open("x") as stream, contextlib.redirect_stdout(stream):
            sys.settrace(observe)
            baseline.main()
    finally:
        sys.settrace(trace)
        sys.argv = argv
        os.chdir(cwd)
        sys.path.pop(0)
    log = out / "author.txt"
    log.write_text(log.read_text().replace(str(out), "$XI"))
    check(state, "author main frame not captured")
    return state


def evaluate(y, pred, score):
    y, pred = np.asarray(y), np.asarray(pred)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(TN=tn, FP=fp, FN=fn, TP=tp, n=len(y), accuracy=(tp+tn)/len(y),
                precision=tp/(tp+fp) if tp+fp else 0.0, recall=tp/(tp+fn),
                auc_roc=float(roc_auc_score(y, score)))


def run(src, dest):
    inputs = Pinned(src)
    out = inputs.new(dest)
    cached = PHASE / "r1/official"
    for f in ("motor_condition_eval.json", "motor_condition_baseline.json"):
        inputs.path("outputs/"+f, sha(cached/f))
    cfg = inputs.cfg("motor_condition")
    check(len(cfg["datasets"]) == 32 and len(cfg["test_datasets"]) == 4, "neural split changed")
    s = official(inputs, out)
    raw = json.loads((out / "official.json").read_text())
    old = json.loads((cached / "motor_condition_baseline.json").read_text())
    check(s["X_train"].shape == (601, 20) and s["X_test"].shape == (152, 20), "feature shapes")
    check(len(s["train_datasets"]) == 16 and len(s["test_datasets"]) == 4, "wrong file count")
    check(set(p for _, p in s["test_datasets"]) == set(cfg["test_datasets"].values()), "test identities")
    check(set(p for _, p in s["train_datasets"]) <= set(cfg["datasets"]), "training identities")
    np.testing.assert_allclose(s["X_train"].mean(0), s["scaler"].mean_)
    file_rows, window_rows, y_nn, score_nn = [], [], [], []
    for split in ("train", "test"):
        start = 0
        for label, rel in s[split+"_datasets"]:
            file = inputs.path(rel)
            data = pd.read_csv(file)
            cls = int(label == "degraded")
            check(cls == int("degrade" in rel), rel)
            current = data["current3"].to_numpy()
            starts = range(0, len(data)-64, 32)  # exact exclusive stop of extract_window_features
            count = len(starts)
            row = dict(split=split, file=rel, restricted=cls, csv_rows=len(data),
                       windows=count, last_exclusive=starts[-1]+64, nn_frames=None,
                       threshold_pos=None, svm_pos=None, rf_pos=None, nn_pos=None)
            for j, offset in enumerate(starts, start):
                i_ma = float(abs(current[offset:offset+64]).mean())
                check(i_ma == s[split+"_currents"][j] and cls == s["y_"+split][j], rel)
                if split == "test":
                    window_rows.append(dict(file=rel, first0=offset, end0_exclusive=offset+64,
                                            restricted=cls, abs_current_mA=i_ma, threshold=s["preds"][j],
                                            svm=s["svm_preds"][j], svm_probability=s["svm_probs"][j],
                                            rf=s["rf_preds"][j], rf_probability=s["rf_probs"][j]))
            if split == "test":
                task = file.parents[1].name
                cond = inputs.r1("motor_condition", task, rel)["cond"][:, 2].astype(float)
                check(len(cond) == len(data)-1, rel)
                y_nn.extend([cls]*len(cond))
                score_nn.extend(1-cond)
                row.update(nn_frames=len(cond), nn_pos=int((cond < .5).sum()),
                           **{key+"_pos": int(np.sum(s[arr][start:start+count]))
                              for key, arr in [("threshold", "preds"), ("svm", "svm_preds"), ("rf", "rf_preds")]})
            start += count
            file_rows.append(row)
        check(start == len(s["y_"+split]), "window count mismatch")
    check((len(window_rows), len(y_nn)) == (152, 5062), "wrong sample sizes")
    data = {
        "threshold": (s["y_test"], s["preds"], s["test_currents"]),
        "svm": (s["y_test"], s["svm_preds"], s["svm_probs"]),
        "random_forest": (s["y_test"], s["rf_preds"], s["rf_probs"]),
        "ours": (y_nn, np.asarray(score_nn) > .5, score_nn),
    }
    rows, summary = [], {}
    for method, inputs3 in data.items():
        stats = evaluate(*inputs3)
        expected = raw["ours"] if method == "ours" else raw["baselines"][method]
        prev = old["ours"] if method == "ours" else old["baselines"][method]
        summary[method] = stats
        for k, ref in zip(("accuracy", "precision", "recall", "auc_roc"), PAPER[method]):
            check(abs(stats[k] - expected[k]) < 1e-8, f"independent score mismatch {method}/{k}")
            scale, digits = (1, 2) if k == "auc_roc" else (100, 1)
            local = scale*expected[k]
            rows.append(dict(method=method, unit="frame" if method == "ours" else "64-step window",
                             n=stats["n"], metric=k, scale=scale, paper=ref, local=local,
                             local_minus_paper=local-ref, previous_R1=scale*prev[k],
                             agrees_at_display=round(local, digits) == ref))
    write_tsv(out/"files.tsv", file_rows)
    write_tsv(out/"windows.tsv", window_rows)
    write_tsv(out/"cells.tsv", rows)
    write_json(out/"check.json", dict(kind="official_direct", author=REV, scikit_learn=sklearn.__version__,
                                     command="eval_motor_condition_baselines.main --ours_json outputs/motor_condition_eval.json --window_size 64 --output $XI/official.json",
                                     n_classic_agree=sum(int(r["agrees_at_display"]) for r in rows[:12]),
                                     features=s["feature_names"], threshold_mA=float(s["threshold"]),
                                     counts=summary, sha256=inputs.files))
    print("Table XI", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("new_output")
    args = parser.parse_args()
    run(args.source, args.new_output)

"""Validate offline/eval_chain.py artifacts. No unpickling, training or queue writes."""
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path
import re

from protocol import CHAINS, REV, canonical, require, file_at, sha, source_facts, digest_pairs


def unique(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "duplicate key")
        out[k] = v
    return out


def decode(data):
    value = json.loads(data, object_pairs_hook=unique)
    canonical(value)  # rejects NaN and infinities, including overflowing float literals
    return value


def table(data):
    reader = csv.DictReader(io.StringIO(data.decode()), delimiter="\t")
    require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), "TSV header")
    lines = list(reader)
    require(all(None not in x and None not in x.values() for x in lines), "malformed TSV")
    return lines


LOCK = "6573eed35204f628b1417fab89a03ba8a565233a0bb4032dbcfeab96fc8ebbfd"
raw = Path(__file__).with_name("protocol.json").read_bytes()
require(sha(raw) == LOCK, "protocol altered")
PROTOCOL = decode(raw)
JOBS, RELEASES = PROTOCOL["jobs"], PROTOCOL["releases"]


def is_hash(h):
    return isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) and len(set(h)) > 1


def verify_result(data, digest, spec):
    require(sha(data) == digest, "result hash")
    result = decode(data)
    side = {"AVERAGE", "CLASSIFICATION_5MOTORS", "CLASSIFICATION_J3"}
    require(set(result) - side == set(spec["tasks"]), "result task set")
    so = spec["group"].startswith("so101")
    dims = 8 if spec["group"].startswith("franka") else 6
    windows = [100, 300, 500] if so else [10, 100, 200, 300, 400, 500, 600]
    for task, ref in spec["tasks"].items():
        row = result[task]
        require(type(row["n_steps"]) is int and row["n_steps"] == ref["n"], "step count")
        metrics = [f"J{i+1}" for i in range(dims)]
        if spec["force"]:
            metrics += ["Force", "ForceZ"]
        for key in metrics:
            for suffix in [""] + [f"@{w}" for w in windows if w <= ref["n"]]:
                v = row.get(key + suffix)
                require(type(v) in (int, float) and math.isfinite(v) and v >= 0, "invalid MAE")
    if spec["chain"] == "motor":
        j3 = result["CLASSIFICATION_J3"]
        tp, tn, fp, fn = (j3[k] for k in ("tp", "tn", "fp", "fn"))
        n = sum(r["n"] for r in spec["tasks"].values())
        require(all(type(v) is int and v >= 0 for v in (tp, tn, fp, fn)), "J3 counts")
        require(j3["n_samples"] == n == tp+tn+fp+fn and tp+fn == 2113 and tn+fp == 2949,
                "J3 class totals")
        for key, val in dict(accuracy=(tp+tn)/n, precision=tp/max(1, tp+fp), recall=tp/(tp+fn)).items():
            require(math.isclose(j3[key], val, abs_tol=1e-7), "J3 metric")
        require(0 <= j3["auc_roc"] <= 1, "J3 AUC")
    return result


def verify_artifacts(rows, spec, digest):
    require(len(rows) == len(spec["tasks"]) and {r["task"] for r in rows} == set(spec["tasks"]),
            "artifact task set")
    for row in rows:
        ref = spec["tasks"][row["task"]]
        require((row["source"], row["n"], row["group"], row["json_sha256"]) ==
                (ref["source"], str(ref["n"]), spec["group"], digest), "artifact source/count/hash")
        require(is_hash(row["rollout_sha256"]), "rollout digest")


def verify_windows(rows, spec, result):
    wanted = {(task, str(w)) for task, r in spec["tasks"].items()
              for w in [100, 300, 500, 600, "full"] if w == "full" or w <= r["n"]}
    require(len(rows) == len(wanted) and {(r["task"], r["window"]) for r in rows} == wanted, "windows")
    so, fr = (spec["group"].startswith(prefix) for prefix in ("so101", "franka"))
    n_arm = 5 if so else 7 if fr else 4
    metrics = {f"J{i+1}_deg": f"J{i+1}" for i in range(n_arm)}
    metrics["jaw_deg" if so else "finger_replay_mm" if fr else "finger_mm"] = f"J{n_arm+1}"
    if spec["force"]:
        metrics.update(xyz_N="Force", Fz_N="ForceZ")
    for row in rows:
        task, win = row["task"], row["window"]
        n = spec["tasks"][task]["n"] if win == "full" else int(win)
        require(row["n"] == str(n) and row["group"] == spec["group"], "window length/group")
        suffix = "" if win == "full" else "@" + win
        source = "official" if "J1"+suffix in result[task] else "NPZ-only"
        require(row["source"] == source, "window source")
        for k, metric in metrics.items():
            value = float(row[k])
            require(math.isfinite(value) and value >= 0, "nonfinite window")
            if source == "official":
                require(math.isclose(value, result[task][metric+suffix], abs_tol=2e-5, rel_tol=1e-5),
                        "window/JSON disagreement")


def verify_entries(entries, chain):
    expected = [(job, v) for job in CHAINS[chain] for v in ("raw", "ema")]
    require([(r["job"], r["variant"]) for r in entries] == expected, "missing/duplicate job or parameter track")
    models = {}
    for e in entries:
        job, v = e["job"], e["variant"]
        spec = JOBS[job]
        require(e["config_sha256"] == spec["config_sha256"], "training config")
        require(e["eval_sha256"] == spec["eval_sha256"][v], "evaluation config")
        require(e["selection"] == spec["selection"] and e["result"] == f"{job}/{v}", "selection/path")
        require(type(e["tasks"]) is int and e["tasks"] == len(spec["tasks"]), "task count")
        require(is_hash(e["sha256"]) and e["sha256"] not in RELEASES.values(), "missing or release model")
        parent = spec["parent"]
        require(e["parent"] == parent and e["parent_sha256"] == (models[parent] if parent else None),
                "parent checkpoint")
        if v == "raw":
            require(e["sha256"] not in models.values(), "duplicate checkpoint across jobs")
            models[spec["model"]] = e["sha256"]
        require(models[spec["model"]] == e["sha256"], "raw/EMA checkpoint mismatch")
    return models


def queue_status(events, order, chain):
    rows = [line.split("\t") for line in events.decode().splitlines()]
    require(rows and all(len(r) == 3 for r in rows), "bad queue")
    times = [datetime.fromisoformat(r[0]) for r in rows]
    require(all(t.tzinfo for t in times) and times == sorted(times), "queue times")
    require(order and len(set(order)) == len(order) and set(order) <= set(CHAINS) and chain in order,
            "queue order")
    # offline/serial.sh and native/motor/offline/serial.sh write these events only after
    # successful shell commands. A queue in progress or any failure invalidates the proof.
    expected = [[c, action] for c in order for action in ("start", "trained", "evaluated")]
    actual = [r[1:] for r in rows]
    ends = ["R2", "R2-M"] if order == ["motor"] else ["R2"]
    require(actual[:-2] == expected and actual[-2] in [[e, "complete"] for e in ends]
            and actual[-1] == ["queue", "exit=0"], "incomplete or failed queue")
    return dict(train_exit=0, eval_exit=0, queue_exit=0, event_source="shell-conditional",
                started=rows[order.index(chain)*3][0], evaluated=rows[order.index(chain)*3+2][0],
                closed=rows[-1][0], events_sha256=sha(events))


def model_evidence(src, models):
    observations = {}
    for name, expected in models.items():
        payload = file_at(src, name).read_bytes()
        require(payload and sha(payload) == expected, "output model hash")
        observations[name] = dict(sha256=expected, bytes=len(payload))
    return observations


def verify_files(read, entries, local=False):
    results = {}
    for e in entries:
        name = e["result"]
        spec = JOBS[e["job"]]
        stem = spec["group"]
        rep = read(name + "/" + stem + "_eval.json")
        artifacts = read(name + "/artifacts.tsv")
        tasks = read(name + "/tasks.tsv")
        ids = table(artifacts)
        require(ids, "missing task list")
        digest = ids[0]["json_sha256"]
        verify_artifacts(ids, spec, digest)
        result = verify_result(rep, digest, spec)
        verify_windows(table(tasks), spec, result)
        results[name] = dict(content_sha256=sha(canonical(result)), file=name+"/"+stem+"_eval.json", variant=e["variant"], selection=e["selection"],
                             eval_sha256=e["eval_sha256"], model_sha256=e["sha256"],
                             parent_sha256=e["parent_sha256"], json_sha256=digest, artifacts_sha256=sha(artifacts), tasks_sha256=sha(tasks),
                             tasks=[x["task"] for x in ids], steps=sum(int(x["n"]) for x in ids))
        if local:
            text = read(name + "/eval.log").decode(errors="replace")
            require(("Using EMA parameters from checkpoint" in text) == (e["variant"] == "ema")
                    and ("Loading model from " in text and "/" + spec["model"] + "..." in text),
                    "checkpoint or EMA log")
            if e["variant"] == "ema":
                require(sha(read(name + "/eval_ema.yaml")) == e["eval_sha256"], "EMA config file")
            for item in ids:
                path = name + "/" + stem + "_rollouts/" + item["task"] + "_rollout.npz"
                require(sha(read(path)) == item["rollout_sha256"], "raw rollout hash")
    return results


def inspect_run(base, platform, queue, run, chain):
    """Observe local evidence without creating a receipt or writing into the run."""
    require(chain in CHAINS and JOBS[CHAINS[chain][0]]["platform"] == platform, "wrong execution host")
    require(re.fullmatch(r"(?:motor-)?queue-[A-Za-z0-9_-]+", queue)
            and re.fullmatch("NA-R2-" + chain + r"-[A-Za-z0-9_-]+", run), "invalid run or queue ID")
    base = base.resolve()
    q, r = base / queue, base / run
    require(q == q.resolve() and r == r.resolve(), "linked run")
    events = file_at(q, "events.tsv").read_bytes()
    order = file_at(q, "order.txt").read_text().splitlines()
    status = queue_status(events, order, chain)
    for f in (q / "queue.exit", base / "native-queue.exit" if queue.startswith("queue-") else None):
        if f and f.exists():
            require(f.read_text().strip() == "0", "external queue exit")
    src = r / "code/NeuralActuator"
    require(src == src.resolve(), "linked training tree")
    files, _, objects, blobs = source_facts(src)
    require(digest_pairs(objects) == PROTOCOL["source_sha256"] and digest_pairs(blobs) ==
            PROTOCOL["source_blob_sha256"], "training source files")
    require(digest_pairs(files) == PROTOCOL["dataset_sha256"], "training CSVs")
    roots = list(r.glob("evaluated-*/complete.json"))
    require(len(roots) == 1, "missing or multiple evaluations")
    root = roots[0].parent
    require(root == root.resolve(), "linked evaluation")
    read = lambda name: file_at(root, name).read_bytes()
    entries = decode(read("checkpoints.json"))
    models = verify_entries(entries, chain)
    require(decode(read("complete.json")) == {"chain": chain, "count": len(entries)}, "evaluation receipt")
    produced = file_at(r, "produced.sha256").read_bytes()
    listed = unique((name, h) for h, name in (row.split(maxsplit=1) for row in produced.decode().splitlines()))
    require(all(listed.get(k) == v for k, v in models.items()), "produced model inventory")
    checked = model_evidence(src, models)
    training = file_at(r, "train.log").read_bytes()
    text = training.decode(errors="replace")
    qlog = file_at(q, chain + ".log").read_bytes()
    require(training in qlog and Path(text.splitlines()[0]).name == run, "run/log mismatch")
    require("Training chain complete." in text and "Traceback (most recent call last)" not in text
            and "Training terminated immediately" not in text, "abnormal training")
    chunks = re.split(r"(?m)^Training (\w+)$", text)
    require(chunks[1::2] == CHAINS[chain], "training order")
    stops = {}
    for job, part in zip(chunks[1::2], chunks[2::2]):
        spec = JOBS[job]
        require(f"Loading config from configs/{job}.yaml..." in part and "Done." in part,
                "training log incomplete")
        require(f"Random seed: {spec['seed']}\n" in part, "invalid seed")
        stops[job] = "early_stop" if "EARLY STOPPING" in part else "normal_exit"
        parent = spec["parent"]
        if parent:
            require(models[parent]+"  "+parent in part and f"Loading pretrained params from {parent}..." in part,
                    "parent not loaded")
        else:
            require("Loading pretrained params from" not in part, "unexpected initialization")
    eval_log = file_at(q, chain + "-eval.log").read_bytes()
    require(Path(eval_log.decode().strip().splitlines()[-1]).name == root.name, "evaluation log mismatch")
    results = verify_files(read, entries, local=True)
    return dict(platform=platform, queue=queue, run=run, chain=chain, upstream=REV, order=order,
                status=status, events=events.decode().splitlines(), dataset_sha256=digest_pairs(files),
                split_sha256={j: JOBS[j]["split_sha256"] for j in CHAINS[chain]},
                checksums=dict(training=sha(training), produced=sha(produced), evaluation=sha(eval_log),
                               checkpoints=sha(read("checkpoints.json"))),
                observed_models=checked, termination=stops, results=results)

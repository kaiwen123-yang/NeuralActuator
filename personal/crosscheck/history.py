"""Adapters for the committed R0/R1 files, two stopped queues and interim motor cases."""
import math

from protocol import REV, R0_HASH, file_at, require, sha
from evidence import JOBS, RELEASES, PROTOCOL, table, is_hash, verify_result, verify_windows, verify_artifacts


def check_public(branch, prefix):
    r0 = prefix + "/r0/"
    r1 = prefix + "/r1/"
    catalog = branch.json(r0 + "inventory.json")
    require(catalog["original"] == REV and catalog["csv_count"] == PROTOCOL["files"]
            and catalog["distinct_blobs"] == PROTOCOL["distinct_files"], "inventory mismatch")
    require(sha(branch.read(r0 + "training.tsv")) == R0_HASH, "16-config R0 manifest")
    weights = table(branch.read(r1 + "weights.tsv"))
    require(len(weights) == len(RELEASES) and
            {r["file"]: r["sha256"] for r in weights} == RELEASES, "weights list")
    ids = table(branch.read(r1 + "artifacts.tsv"))
    rows = table(branch.read(r1 + "tasks.tsv"))
    facts = branch.json(r1 + "verification.json")
    groups = facts["groups"]
    require(groups == dict(weight_all=9, force_sensor=12, no_load_no_gripper=8, no_load_with_gripper=2,
                           motor_condition=4, so101_weight=6, franka_lift_hold=5), "R1 groups")
    require(facts["rollouts"] == len(ids) == 46 and facts["step_count"] == sum(int(r["n"]) for r in ids) == 38544
            and facts["available_windows"] == len(rows) == 212, "R1 totals")
    hashes = {}
    for group in groups:
        spec = JOBS[group]
        parts = [r for r in ids if r["group"] == group]
        digest = parts[0]["json_sha256"]
        verify_artifacts(parts, spec, digest)
        result = verify_result(branch.read(r1 + "official/" + group + "_eval.json"), digest, spec)
        verify_windows([r for r in rows if r["group"] == group], spec, result)
        hashes[group] = digest
    return dict(artifact_sha256=sha(branch.read(r1 + "artifacts.tsv")), tasks_sha256=sha(branch.read(r1 + "tasks.tsv")),
                path=r1, platform=branch.platform, commit=branch.commit, rollouts=46, steps=38544,
                windows=212, release_hashes_checked=len(weights), config_hashes_checked=16, json_sha256=hashes)


def check_weight_stop(branch, local=None):
    """Use the terminal evidence in preference to stale or copied progress.json files."""
    digest = JOBS["weight_all"]["config_sha256"]
    if branch.platform == "personal":
        path = "reports/phase1/supplement_20261210/evidence/r2_incident.json"
        data = branch.json(path)
        run, queue, lines = data["training"], data["queue"], data["queue_events"]
        require(data["upstream"] == REV and data["source_sha256"]["weight_all.yaml"] == digest, "main config")
        expected = data["source_sha256"]["events.tsv"]
        last = data["tensorboard"]["scalars"]["Loss/Train_Total"]["step"]
        failed = data["failure"]["zero_based_epoch"]
        request = data["failure"]["allocation_bytes"]
        models = {k: v["sha256"] for k, v in data["checkpoint"].items()}
    else:
        root = "reports/dev2/review-20261210/"
        path = root + "failure/failure.json"
        data = branch.json(path)
        final = branch.json(root + "weight-final/status.json")
        progress = branch.json(root + "weight-final/plots/progress.json")
        run, queue, lines = progress["run"], progress["queue"], data["queue"]
        require(final["queue_events"] == lines and final["revision"] == REV and
                progress["config_sha256"] == final["training_config"] == digest, "dev2 config")
        receipts = {r["path"]: r["sha256"] for r in table(branch.read(root + "failure/receipt.tsv"))}
        expected = receipts[queue + "/events.tsv"]
        require(receipts["review/trainer-exit/weight_all.yaml"] == digest and
                is_hash(receipts[run + "/train.log"]), "dev2 receipts")
        last, failed = data["last_completed_epoch"], data["first_attempted_epoch_256"]
        request = data["requested_bytes"]
        models = {r["selection"]: r["sha256"] for r in table(branch.read(root + "failure/weights.tsv"))}
        require(all(progress["checkpoints"][f"weight_all_params_{k}.pkl"] == h for k, h in models.items()),
                "dev2 model snapshot")
    require(len(models) == 4 and all(map(is_hash, models.values())), "failed run model digests")
    require(sha(("\n".join(lines) + "\n").encode()) == expected, "queue digest")
    require([s.split("\t")[1:] for s in lines] ==
            [["weight", "start"], ["weight", "train_failure=1"], ["queue", "exit=1"]], "weight failure events")
    require(last == 1999 and failed == 2000, "weight terminal epoch")
    observed = None
    if local is not None and branch.platform == "personal":
        local = local.resolve()
        observed = {}
        expected_files = {queue+"/events.tsv": expected, queue+"/weight.log": data["logs"]["weight.log"]["sha256"],
                          run+"/train.log": data["logs"]["train.log"]["sha256"]}
        expected_files.update({run+"/code/NeuralActuator/outputs/weight_all_params_"+k+".pkl": h
                               for k, h in models.items()})
        for key, fingerprint in expected_files.items():
            observed[key] = sha(file_at(local, key).read_bytes())
            require(observed[key] == fingerprint, "historical bytes changed")
    return dict(platform=branch.platform, commit=branch.commit, path=path, run=run, queue=queue, chain="weight",
                local_sha256=observed,
                job="weight_all", config_sha256=digest, train_exit=1, eval_exit=None, queue_exit=1,
                last_epoch=last, failed_epoch=failed, attempted_horizon=256, allocation_bytes=request,
                events_sha256=expected, events=lines, asof=lines[-1].split("\t")[0], snapshot_sha256=models,
                state="运行失败", eligible=False)


def check_motor(branch):
    spec = JOBS["motor_condition"]
    root = "reports/dev2/motor-xi-20261211/"
    current = branch.json("reports/dev2/review-20261211/motor.json")
    capture = branch.json(root + "capture.json")
    require(current["revision"] == REV and current["config"] == spec["config_sha256"], "motor config")
    require(current["run"] == capture["run"] and current["queue"] == capture["queue"], "motor run")
    require([s.split("\t")[1:] for s in current["events"]] == [["motor", "start"]], "motor snapshot")
    seen = []
    for name in sorted(branch.blobs):
        if name.startswith("reports/dev2/review-") and name.endswith("/progress.json"):
            obj = branch.json(name)
            if obj["job"] != "motor_condition":
                continue
            require(obj["config_sha256"] == spec["config_sha256"] and obj["queue"] == current["queue"]
                    and obj["run"] == current["run"], "motor progress conflict")
            seen.append(dict(asof=obj["asof"], updates=obj["observed_updates"], path=name))
    seen.sort(key=lambda x: x["asof"])
    require(seen, "motor progress missing")
    cases = []
    checks = table(branch.read(root + "checksums.tsv"))
    windows = table(branch.read(root + "windows.tsv"))
    summaries = table(branch.read(root + "table-xi.tsv"))
    by_task = table(branch.read(root + "by-task.tsv"))
    require(len(windows) == 140 and len(summaries) == len(checks) == 7 and len(by_task) == 28,
            "motor snapshot totals")
    for item in checks:
        s, v = item["selection"], item["variant"]
        require((s, v) == ("official", "raw") or (s in ("best_train", "best_test", "last")
                and v in ("raw", "ema")), "motor case")
        case = s + "-" + v
        h = RELEASES["omx_motor_condition.pkl"] if s == "official" else capture["files"][s]["sha256"]
        require(item["sha256"] == h and is_hash(h) and item["source"] == REV and
                item["base_config"] == spec["config_sha256"] and item["eval_config"] == spec["eval_sha256"][v]
                and item["script"] == spec["script"] and item["cli_sha256"] == spec["cli_sha256"]
                and item["exit_code"] == "0" and item["check"] == "pass", "motor case metadata")
        path = root + "outputs/" + case + "-"
        result = verify_result(branch.read(path + "motor_condition_eval.json"), item["json_sha256"], spec)
        verify_windows([r for r in windows if r["case"] == case], spec, result)
        raw = branch.read(path + "baselines.json")
        require(sha(raw) == item["baseline_sha256"], "baseline digest")
        baseline = branch.json(path + "baselines.json")
        require((baseline["train_windows"], baseline["test_windows"]) == (601, 152),
                "64-frame classifier windows")
        j3 = result["CLASSIFICATION_J3"]
        summary, = [x for x in summaries if x["case"] == case]
        for k in ["accuracy", "precision", "recall", "auc_roc"]:
            require(abs(float(summary[k])-j3[k]) <= 1e-7 and baseline["ours"][k] == j3[k], "J3 summary")
        rows = [r for r in by_task if r["case"] == case]
        require({r["task"] for r in rows} == set(spec["tasks"]) and len(rows) == 4, "motor tasks")
        for row in rows:
            ref = result[row["task"]]
            require(int(row["n"]) == ref["n_steps"] and is_hash(row["npz_sha256"]), "motor trajectory")
            for col, key in [("Force_N", "Force"), ("Fz_N", "ForceZ"), ("grip_mm", "J5")]:
                require(math.isclose(float(row[col]), ref[key], abs_tol=1e-7), "motor task score")
        constrained, = [r for r in rows if r["task"] == "pick_place_object_200g_degrade"]
        cases.append(dict(case=case, path=path+"motor_condition_eval.json", sha256=h, config=item["eval_config"],
                          step=None if summary["step"] == "NA" else int(summary["step"]),
                          tp=j3["tp"], tn=j3["tn"], fp=j3["fp"], fn=j3["fn"],
                          restricted200_N=float(constrained["Force_N"]),
                          json_sha256=item["json_sha256"], baseline_sha256=item["baseline_sha256"],
                          eval_exit=int(item["exit_code"]), ended=item["ended"], tasks=[r["task"] for r in rows],
                          n_samples=j3["n_samples"], accuracy=j3["accuracy"], stop=summary["stop_if_applied"] == "True"))
    require(len({c["case"] for c in cases}) == 7, "duplicate motor case")
    return dict(platform="dev2", commit=branch.commit, chain="motor", job="motor_condition", run=current["run"],
                queue=current["queue"], path=root+"capture.json", config_sha256=current["config"],
                events=current["events"], asof=capture["read_verified"], updates=capture["completed_updates_in_console"],
                snapshot=capture["snapshot"], progress=seen, train_exit=None, eval_exit=None, queue_exit=None,
                state="训练中（历史快照）", eligible=False, cases=cases)


def direct_checks(branch, local=None):
    checkpoint = dict(weight_all="omx_weight_all_ema.pkl", force_sensor="omx_force_sensor.pkl")
    expected = {task: (group, spec) for group in checkpoint for task, spec in JOBS[group]["tasks"].items()}
    if branch.key == "main":
        root = "reports/phase1/supplement_20261210/"
        meta = branch.json(root + "evidence/paired_check.json")
        path = root + "raw/paired.json"
        require(sha(branch.read(path)) == meta["paired_sha256"], "paired digest")
        paired = branch.json(path)
        require(paired["rev"] == REV == meta["revision"] and meta["rows"] == 21, "paired inputs")
        source = paired["results"]
        reports = table(branch.read(root + "tables/artifacts.tsv"))
        run = branch.json(root + "evidence/run.json")["measured"]
        require(run == "measured-21-20261210-2203", "direct run ID")
        windows = None
    else:
        root = "reports/dev2/review-20261210/direct/"
        path = root + "verification.json"
        meta = branch.json(path)
        require(meta["version"] == REV and meta["stage"] == "R1-D", "direct source")
        run = meta["run"]
        source = table(branch.read(root + "sources.tsv"))
        reports = table(branch.read(root + "tasks.tsv"))
        windows = table(branch.read(root + "windows.tsv"))
        wanted = {(task, str(n), str(w), str(n if w == "full" else w)) for task, (_, spec) in expected.items()
                  for n in [spec["n"]] for w in [100, 300, 500, 600, "full"] if w == "full" or w <= n}
        require(len(windows) == meta["windows"] == len(wanted) == 99 and
                {(r["task"], r["n"], r["window"], r["used"]) for r in windows} == wanted, "R1-D windows")
    require(len(reports) == len(source) == 21 and {r["task"] for r in reports} ==
            {r["task"] for r in source} == set(expected), "R1-D task list")
    for item in source:
        task = item["task"]
        group, ref = expected[task]
        row, = [r for r in reports if r["task"] == task]
        model = checkpoint[group]
        require(group == item["group"] and item["source"] == ref["source"] and int(row["n"]) == ref["n"]
                and item["checkpoint"] == model, "R1-D task identity")
        if branch.key == "main":
            require(item["n"] == ref["n"] and item["checkpoint_sha256"] == RELEASES[model]
                    and item["csv_sha256"] == row["csv_sha256"] == ref["csv_sha256"]
                    and item["force_only"]["npz_sha256"] == row["force_only_sha256"]
                    and item["rollout"]["npz_sha256"] == row["rollout_sha256"], "R1-D paired hashes")
            if local:
                for suffix, key in ((".npz", "force_only_sha256"), (".log", "inference_log_sha256")):
                    require(sha(file_at(local.resolve().parent, run+"/"+task+suffix).read_bytes()) == row[key],
                            "direct file mismatch")
        else:
            require(item["sha256"] == RELEASES[model] and item["config_sha256"] == JOBS[group]["config_sha256"]
                    and is_hash(item["output_sha256"]) and
                    sum(int(row[k]) for k in ("tp", "tn", "fp", "fn")) == ref["n"], "R1-D dev2 evidence")
    require(sum(int(r["n"]) for r in reports) == meta["steps"] == 15037, "R1-D steps")
    return dict(platform=branch.platform, commit=branch.commit, run=run, path=path, tasks=len(source),
                steps=meta["steps"], windows=len(windows) if windows else None,
                raw_verified=bool(local and branch.key == "main"))


def check_personal_files(branch, local):
    root = local.resolve()
    prefix = "upstream/NeuralActuator/"
    ids = table(branch.read("reports/phase1/r1/artifacts.tsv"))
    for row in ids:
        g, t = row["group"], row["task"]
        require(t in JOBS[g]["tasks"], "unknown local task")
        target = prefix + f"outputs/{g}_rollouts/{t}_rollout.npz"
        require(sha(file_at(root, target).read_bytes()) == row["rollout_sha256"], "R1 raw rollout")
    weights = table(branch.read("reports/phase1/r1/weights.tsv"))
    for item in weights:
        path = (prefix + "checkpoints/" if item["primary"] == "1" else "extra_weights/") + item["file"]
        require(item["file"] in RELEASES and sha(file_at(root, path).read_bytes()) == RELEASES[item["file"]],
                "local release SHA-256")
    return dict(weights=len(weights), rollouts=len(ids))


def check_extra(read, commit, local=None):
    releases = dict(weight_all="omx_weight_all.pkl", pick_place="omx_pick_place.pkl",
                    so101_extended="so101_weight_extended.pkl")
    raw = read("run.json")
    from evidence import decode
    meta = decode(raw)
    require(meta["revision"] == REV and meta["gpu"]["exit"] == 0 and
            sha(read("gpu.txt")) == meta["gpu"]["log_sha256"], "R3-R revision/GPU")
    ids = table(read("artifacts.tsv"))
    windows = table(read("windows.tsv"))
    official = table(read("all_official_windows.tsv"))
    require(len(ids) == meta["tasks"] == 24 and len(windows) == meta["windows"] == 116 and
            len(official) == 152 and sum(int(x["n"]) for x in ids) == meta["steps"] == 17638, "R3-R totals")
    require([j["group"] for j in meta["jobs"]] == list(releases), "R3-R model list")
    hashes = {}
    for job in meta["jobs"]:
        group = job["group"]
        ref = JOBS[group]
        model = releases[group]
        log = read(group+".txt")
        require(job["model"] == model and job["model_sha256"] == RELEASES[model] and
                job["config_sha256"] == ref["config_sha256"] and job["script_sha256"] == ref["cli_sha256"]
                and job["parameter_key"] == "params" and job["variant"] == "raw" and job["exit"] == 0
                and sha(log) == job["log_sha256"] and b"Using EMA parameters" not in log, "R3-R role or log")
        digest = job["result_sha256"]
        parts = [r for r in ids if r["group"] == group]
        verify_artifacts(parts, ref, digest)
        result = verify_result(read(group + "_eval.json"), digest, ref)
        verify_windows([r for r in windows if r["group"] == group], ref, result)
        for r in parts:
            task = r["task"]
            require(r["csv_sha256"] == ref["tasks"][task]["csv_sha256"] and
                    r["model_sha256"] == RELEASES[model], "R3-R input")
            if local:
                file = file_at(local.resolve(), f"{group}/{group}_rollouts/{task}_rollout.npz")
                require(sha(file.read_bytes()) == r["rollout_sha256"], "R3-R local trajectory")
        actual = {(r["task"], r["window"]) for r in official if r["group"] == group}
        expected = {(k, "full" if j == "J1" else j[3:]) for k in ref["tasks"] for j in result[k]
                    if j == "J1" or j.startswith("J1@")}
        require(actual == expected, "R3-R evaluator windows")
        hashes[group] = digest
    for row in windows + official:
        require(sum(int(row[k]) for k in ("tp", "tn", "fp", "fn")) == int(row["n"]), "gate total")
    return dict(platform="personal", path="reports/personal/r3r/run.json", commit=commit,
                input="Git" if commit else "local", sha256=sha(raw), result_sha256=hashes,
                tasks=len(ids), windows=len(windows), evaluator_windows=len(official),
                steps=meta["steps"], local_npz_verified=local is not None, eligible_for_r2=False)

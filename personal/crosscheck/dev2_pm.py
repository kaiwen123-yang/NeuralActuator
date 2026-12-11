"""Read the two later CPU motor captures; each reuses the same held-out frames."""
import math
from evidence import JOBS, RELEASES, table, unique, is_hash
from protocol import REV, require, sha

PM = "reports/dev2/dev2-20261211-pm/"
SPEC = JOBS["motor_condition"]


def close(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-6)


def get_cases(branch, root, morning, status):
    capture = branch.json(root+"capture.json")
    epochs = branch.json(root+"epoch-mapping.json")
    ver = branch.json(root+"verification.json")
    require(capture["run"] == morning["run"] and capture["queue"] == morning["queue"]
            and capture["stage"] == "periodic" and capture["started"] <= status["asof"],
            "dev2 PM capture identity")
    require(ver["code"] == REV and ver["per_case_n"] == 5062 and ver["repeated_test_trajectories"] is True
            and (ver["trained_cases"], ver["official_cases"]) == (6, 1), "dev2 PM case scope")
    def read(name):
        return table(branch.read(root+name+".tsv"))
    checks = unique((r["selection"]+"-"+r["variant"], r) for r in read("checksums"))
    summary = unique((r["case"], r) for r in read("summary"))
    by = unique(((r["case"], r["task"]), r) for r in read("by-task"))
    frames = unique(((r["case"], r["task"]), r) for r in read("frames.sha256"))
    axis = unique(((r["case"], r["task"]), r) for r in read("axis-errors"))
    win = unique(((r["case"], r["task"], r["window"]), r) for r in read("windows"))
    bad = unique(((r["case"], r["task"], int(r["index_zero"])), r) for r in read("misclassified"))
    cases = []
    require(set(checks) == set(summary) == {c["case"] for c in morning["cases"]}
            and set(frames) == set(axis) == set(by) == {(name, task) for name in checks for task in SPEC["tasks"]}
            and len(by) == ver["rollouts"] == 28 and len(win) == ver["windows"] == 140, "dev2 PM shape")
    for (name, task, index), row in bad.items():
        restricted = "degrade" in task
        require((name, task) in frames and 0 <= index < SPEC["tasks"][task]["n"]
                and restricted == (float(row["p_normal"]) >= .5)
                and row["error"] == ("FN" if restricted else "FP"), "dev2 PM classification threshold")
    for name, rec in checks.items():
        tag, variant = rec["selection"], rec["variant"]
        record = summary[name]
        if tag == "official":
            h = RELEASES["omx_motor_condition.pkl"]
            step = None
        else:
            source = capture["files"][tag]
            h = source["sha256"]
            step = epochs[tag]["inferred_zero_based_epoch"]
            require(source["copy_verified"] is True and source["dual_source_match"] is True
                    and source["source_modified"] <= capture["started"] and source["bytes"] > 0
                    and step == int(record["step"]) <= status["last_step"], "dev2 PM source")
            if tag in ("best_train", "best_test"):
                require(status["files"][source["file"]]["sha256"] == h, "dev2 PM best weight")
        require(is_hash(h) and rec["sha256"] == h and rec["source"] == REV and rec["device"] == "CPU"
                and rec["backend"] == "MJX" and rec["script"] == SPEC["script"] and
                rec["cli_sha256"] == SPEC["cli_sha256"] and rec["base_config"] == SPEC["config_sha256"]
                and rec["eval_config"] == SPEC["eval_sha256"][variant] and rec["check"] == "pass"
                and rec["exit_code"] == "0" and is_hash(rec["json_sha256"]) and is_hash(rec["baseline_sha256"]),
                "dev2 PM evaluation record")
        for task, spec in SPEC["tasks"].items():
            key = (name, task)
            f, score, errors = frames[key], by[key], axis[key]
            require(f["csv_sha256"] == spec["csv_sha256"] and f["rollout_sha256"] == score["npz_sha256"]
                    and is_hash(f["rollout_sha256"]) and is_hash(f["scores_sha256"])
                    and int(f["frames"]) == int(score["n"]) == spec["n"]
                    and int(f["label"]) == int("degrade" in task)
                    and sum(k[:2] == key for k in bad) == int(score["incorrect"]), "dev2 PM frame list")
            require(close(score["Force_N"], sum(float(errors[k]) for k in ("Fx_N","Fy_N","Fz_N"))/3)
                    and close(score["Fz_N"], errors["Fz_N"]), "dev2 PM per-axis force")
            for w in ("100", "300", "500", "600", "full"):
                row = win[name, task, w]
                joints = [float(row[f"J{i}_deg"]) for i in range(1, 5)]
                require(int(row["n"]) == (spec["n"] if w == "full" else int(w)) and
                        close(row["arm_deg"], sum(joints)/4), "dev2 PM window")
                if w == "full":
                    require(close(row["finger_mm"], score["grip_mm"]) and
                            all(close(score[f"J{i+1}"], a) for i, a in enumerate(joints)), "dev2 PM full arm")
        fp, fn = [sum(k[0] == name and row["error"] == kind for k, row in bad.items()) for kind in ("FP","FN")]
        tp, tn = 2113-fn, 2949-fp
        require([int(record[k]) for k in ("tp","tn","fp","fn")] == [tp,tn,fp,fn]
                and close(record["accuracy"], (tp+tn)/5062) and close(record["precision"], tp/(tp+fp))
                and close(record["recall"], tp/2113) and close(record["F1"], 2*tp/(2*tp+fp+fn))
                and close(record["auc_roc"], record["auc_author"]), "dev2 PM confusion")
        scores = [v for (c,t),v in by.items() if c == name]
        ok = all(float(t["worst_deg"]) < .8 and float(t["grip_mm"]) < .15 for t in scores)
        force = all(float(t["Force_N"]) < .25 for t in scores)
        classification = (tp+tn)/5062 >= .999
        stop = ok and force and classification
        require([record[k] for k in ("position_ok","force_ok","class_ok","stop_if_applied")] ==
                [str(x) for x in (ok, force, classification, stop)], "dev2 PM stopping conditions")
        cases.append(dict(case=name, step=step, sha256=h, config=rec["eval_config"], json_sha256=rec["json_sha256"],
                          baseline_sha256=rec["baseline_sha256"], eval_exit=0, n_samples=5062, accuracy=(tp+tn)/5062,
                          tp=tp, tn=tn, fp=fp, fn=fn, ended=rec["ended"], stop=stop,
                          worst_arm_deg=float(record["worst_deg"]), worst_grip_mm=float(record["worst_grip_mm"]),
                          restricted200_N=float(record["restricted200_N"]), sync_ms=float(record["ms_mean"])))
    return dict(snapshot=capture["snapshot"], started=capture["started"], path=root+"capture.json",
                cases=cases, original_output_json_available=False)


def check_pm(branch, morning):
    if PM+"checksums.sha256" not in branch.blobs:
        return morning
    index = unique((name,h) for h,name in (row.split("  ",1) for row in
                   branch.read(PM+"checksums.sha256").decode().splitlines()))
    require(all(sha(branch.read(name)) == h for name, h in index.items()) and
            all(p in index or p == PM+"checksums.sha256" for p in branch.blobs if p.startswith(PM)),
            "dev2 PM checksums")
    tests = table(branch.read(PM+"tests.tsv"))
    losses = unique((int(r["step"]), r) for r in table(branch.read(PM+"loss.tsv")))
    require([int(r["step"]) for r in tests] == list(range(100, len(tests)*100+1, 100)), "dev2 test sequence")
    observations, captures = [], [dict(snapshot=morning["snapshot"], started=morning["asof"], path=morning["path"],
                                       cases=morning["cases"], original_output_json_available=True)]
    for t in tests:
        step = int(t["step"])
        require((float(t["accuracy"]) >= .999) == (t["class_pass"] == "True")
                and losses[step]["loss"] == t["train"] and losses[step]["val"] == t["val"],
                "dev2 PM test/loss mismatch")
        if float(t["pick_place_object_200g_degrade_N_2dp"]) > .25:
            require(t["force_pass"] == t["all_pass"] == "False", "dev2 force mismatch")
    for name, folder in (("initial", "xi"), ("status", "latest")):
        item = branch.json(PM+name+".json")
        require(item["run"] == morning["run"] and item["queue"] == morning["queue"] and
                item["revision"] == REV and item["config"] == SPEC["config_sha256"]
                and item["events"] == morning["events"] and item["exit_code"] is None
                and item["produced"] is False and item["completed_evaluations"] == 0
                and item["service"]["ActiveState"] == "active", "dev2 PM not same live run")
        require(item["last_step"]+1 == item["train_events"] and not item["missing_train"]
                and not item["nonfinite_train"], "dev2 PM progress")
        subset = [r for r in tests if int(r["step"]) <= item["last_step"]]
        last = item["latest_complete_test"]
        require(all(str(v) == subset[-1][k] for k,v in last.items()), "dev2 last test")
        counts = item["counts"]
        for k, field in [("position","position_pass"), ("classification","class_pass"),
                         ("force","force_pass"), ("all_pass","all_pass")]:
            require(sum(r[field] == "True" for r in subset) == counts[k], "dev2 stop counts")
        require(len(subset) == counts["tests"] and counts["both"] ==
                sum(r["position_pass"] == r["class_pass"] == "True" for r in subset), "dev2 test count")
        observations.append(dict(asof=item["asof"], train_events=item["train_events"], last_step=item["last_step"],
                                 counts=counts, last_test=last, path=PM+name+".json"))
        captures.append(get_cases(branch, PM+folder+"/", morning, item))
    require(close(losses[item["last_step"]]["loss"], item["last_loss"]), "dev2 last sampled loss")
    identities = {}
    for snap in captures:
        for c in snap["cases"]:
            k = c["sha256"], c["case"].rsplit("-", 1)[-1]
            require(identities.setdefault(k, c["json_sha256"]) == c["json_sha256"], "same model different result")
    return dict(morning, asof=observations[-1]["asof"], path=PM+"status.json",
                snapshot=captures[-1]["snapshot"], cases=captures[-1]["cases"],
                updates=None, train_events=observations[-1]["train_events"], monitor=observations,
                sampled_loss_rows=len(losses), pm_files_verified=len(index), snapshots=captures,
                distinct_model_tracks=len(identities), unique_heldout_frames=5062,
                eligible=False)

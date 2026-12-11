"""Inspect D54's own release, diagnostic and queue folders. Never import server scripts."""
import math
import re

from evidence import (JOBS, RELEASES, decode, is_hash, table, unique, verify_artifacts,
                      verify_result, verify_windows)
from protocol import CHAINS, PROJECT, REV, canonical, file_at, git, require, sha
from server96 import ROOT, CODES, PARENTS

ORDERS = "W1 W2 W3 W4 S1 F1 F2 P1 P2 P3 O1 U1 U2 X1 X2".split()
PUBLISHED = {"weight_all": "omx_weight_all_ema.pkl", "force_sensor": "omx_force_sensor.pkl"}
LABELS = dict(training="训练中（历史快照）", preparing="准备中", pending="待执行（已列入队列）",
              failed="运行失败", evaluating="评估中（历史快照）", evaluation_incomplete="评估不完整",
              blocked_diagnostic="诊断未通过", blocked_parent="缺父权重", complete="已运行待验收")


def zero(value):
    return type(value) is int and value == 0


def script_warnings(branch):
    """Report static concerns in the observed revision, never infer whether that revision ran."""
    warnings = []
    if "server96/run.sh" not in branch.blobs:
        return warnings
    if re.search(rb"(?m)^taskset -pc .+ \$$", branch.read("server96/run.sh")):
        warnings.append("server96/run.sh 的 taskset PID 参数为单个 $")
    if (b"stat=dict(at=now()," in branch.read("server96/preflight.py")
            and b"oom_signal=bad,**result" in branch.read("server96/preflight.py")
            and b"at=now(),samples=samples" in branch.read("server96/measure.py")):
        warnings.append("server96/preflight.py 汇总时 at 与 measure.observe 返回的同名键重复")
    return warnings


def diagnostics(branch, folder):
    job = next((k for k in PUBLISHED if folder.startswith(k+"-")), None)
    require(job, "unknown D54 diagnostic")
    prefix = ROOT + "diagnostic/" + folder + "/"
    read = lambda name: branch.json(prefix + name) if prefix + name in branch.blobs else None
    summary, rc, success = read("summary.json"), read("exit.json"), read("passed.json")
    updates = read("updates.json")
    logs = [decode(line) for line in branch.read(prefix+"events.jsonl").splitlines()] if (
        prefix+"events.jsonl" in branch.blobs) else []
    synced = [e for e in logs if e["event"] == "synchronized"]
    entry = dict(job=job, directory=folder, stage="diagnostic", attempts=len(synced) if logs else None,
                 accepted_updates=None, exit_code=rc["exit_code"] if rc else None,
                 state="诊断证据不全", eligible_for_r2=False)
    if logs:
        require(logs[0]["event"] == "gpu" and logs[0]["job"] == job and
                logs[0]["config_sha256"] == JOBS[job]["config_sha256"] and
                all(e["pid"] == logs[0]["pid"] for e in logs) and
                [e["at"] for e in logs] == sorted(e["at"] for e in logs), "D54 diagnostic identity")
        entry.update(started=logs[0]["at"], events_sha256=sha(branch.read(prefix+"events.jsonl")),
                     config_sha256=logs[0]["config_sha256"])
    if rc:
        require(type(rc["exit_code"]) is int and rc["peaks"] == read("peak.json"), "D54 peak record")
        entry.update(at=rc["at"], samples=rc["samples"], peak=rc["peaks"]["all"],
                     exit_sha256=sha(branch.read(prefix+"exit.json")))
    if rc and not zero(rc["exit_code"]):
        entry["state"] = "诊断进程失败"
        if synced:
            last = synced[-1]
            entry.update(last_window=last["window"], last_loss=last["loss"], last_grad_finite=last.get("grad_finite"),
                         last_max_param_delta=last["max_param_delta"],
                         observed_parameter_changes=sum((r["max_param_delta"] or 0)>0 for r in synced))
        return entry
    if not summary:
        return entry
    require(summary["job"] == job and summary["directory"] == folder and rc is not None
            and summary["exit_code"] == rc["exit_code"], "D54 diagnostic identity")
    if summary["status"] == "failed":
        entry["state"] = "诊断未通过"
        return entry
    require(summary["status"] == "passed" and summary["oom_signal"] is False and success and
            success["job"] == job and success["updates"] == updates and len(updates) >= 6 and
            summary["peaks"] == rc["peaks"], "D54 diagnostic evidence")
    require(logs and logs[-1]["event"] == "passed" and logs[-1]["updates"] == len(updates)
            and logs[0]["pid"] == success["process"], "D54 diagnostic events")
    require(len(synced) == len(updates), "D54 sync count")
    batch = 16 if job == "weight_all" else 32
    count = {h: 0 for h in (128, 256, 320)}
    accepted = []
    total_skipped = consecutive = 0
    for i, (u, ev) in enumerate(zip(updates, synced)):
        h = u["window"]
        require(h in count, "D54 window")
        count[h] += 1
        require((u["batch"], u["repeat"], u["step_before"], u["step_after"]) ==
                (batch, count[h], i, i + 1) and u["backend"] == "gpu"
                and all(ev[k] == v for k, v in u.items()), "D54 sync shape/step/parameters")
        actual = u["finite"] and u["max_param_delta"] > 0 and u.get("grad_finite", True)
        require(u.get("accepted", True) == actual and (u.get("grad_finite", True) or u["max_param_delta"] == 0),
                "D54 rejected optimizer attempt")
        if "grad_finite" in u:
            if u["grad_finite"]:
                consecutive = 0
            else:
                consecutive += 1
                total_skipped += 1
            require(consecutive == u["notfinite_count"] and total_skipped == u["total_notfinite"]
                    and u["x64"] is True and (not actual or not u["nan_in_outputs"]),
                    "D54 optimizer counter or precision")
        if actual:
            require(math.isfinite(u["loss"]), "D54 nonfinite accepted loss")
            accepted.append(u)
    require([u["window"] for u in accepted] == [128,128,256,256,320,320]
            and [u["window"] for u in updates] == sorted(u["window"] for u in updates),
            "D54 missing valid updates")
    windows = table(branch.read(prefix + "windows.tsv"))
    require(len(windows) == len(summary["windows"]) == 3, "D54 diagnostic window list")
    for i, (win, desc) in enumerate(zip(windows, summary["windows"])):
        h = (128, 256, 320)[i]
        peak = rc["peaks"][str(h)]
        compiled, = [e for e in logs if e["event"] == "compiled" and e["window"] == h]
        completed, = [e for e in logs if e["event"] == "complete" and e["window"] == h]
        require(completed.get("attempts", 2) == count[h] and completed.get("accepted", 2) == 2
                and desc["compile_s"] == compiled["xla_compile_s"]
                and desc["lower_s"] == compiled["lower_s"]
                and desc["first_sync_s"] == accepted[2*i]["update_s"]
                and desc["next_sync_s"] == accepted[2*i+1]["update_s"]
                and all(desc[key] == value for key, value in peak.items())
                and all(str(v) == win[k] for k, v in desc.items() if v is not None),
                "D54 diagnostic summary differs from events")
        require(desc["window"] == int(win["window"]) == h and peak["compute_processes"] == 1
                and float(win["card_mib"]) == desc["card_mib"] == peak["card_mib"] > 0
                and int(win.get("attempts", 2)) == count[h]
                and int(win.get("skipped_nonfinite", 0)) == sum(1 for r in updates if r["window"] == h and not r.get("grad_finite", True))
                and float(win["loss1"]) == accepted[2*i]["loss"]
                and float(win["loss2"]) == accepted[2*i+1]["loss"], "D54 diagnostic TSV")
    entry.update(state="诊断已核对", at=summary["at"], batch=batch, windows=summary["windows"],
                 accepted_updates=len(accepted), rejected=len(updates)-len(accepted),
                 skipped_nonfinite=total_skipped)
    return entry


def check_evaluation(branch, folder, job, variant, model, local=None):
    """Check public tables even when the original evaluator JSON stays on D54."""
    spec = JOBS[job]
    stage = "R1" if variant == "release" else "R2"
    v = "raw" if variant == "release" else variant
    meta = branch.json(folder+"result.json")
    ids = table(branch.read(folder+"artifacts.tsv"))
    windows = table(branch.read(folder+"tasks.tsv"))
    h = ids[0]["json_sha256"]
    require(is_hash(h) and zero(meta["evaluation_exit_code"]), "D54 evaluator exit or digest")
    verify_artifacts(ids, spec, h)
    fields = dict(job=job, group=spec["group"], stage=stage, mode="MJX rollout", variant=variant,
                  checkpoint_sha256=model, base_eval_config_sha256=spec["eval_sha256"]["raw"],
                  eval_config_sha256=spec["eval_sha256"][v], n_steps=sum(int(r["n"]) for r in ids),
                  n_tasks=len(ids), windows=len(windows))
    require(canonical({k: meta[k] for k in fields}) == canonical(fields), "D54 evaluator role")
    wanted = {(k, str(w)) for k, item in spec["tasks"].items()
              for w in [100, 300, 500, 600, "full"] if w == "full" or w <= item["n"]}
    rows = unique(((r["task"], r["window"]), r) for r in windows)
    require(set(rows) == wanted, "D54 evaluator windows")
    dims = 7 if job.startswith("franka") else 5 if job.startswith("so101") else 4
    for (task, win), r in rows.items():
        n = spec["tasks"][task]["n"] if win == "full" else int(win)
        arm = [float(r[f"J{i+1}_deg"]) for i in range(dims)]
        require(r["group"] == spec["group"] and int(r["n"]) == n and all(x >= 0 for x in arm)
                and math.isclose(sum(arm)/dims, float(r["arm_deg"]), abs_tol=2e-5), "D54 joint MAE")
        if spec["force"]:
            xyz = sum(float(r[k]) for k in ("Fx_N", "Fy_N", "Fz_N"))/3
            require(math.isfinite(xyz) and math.isclose(xyz, float(r["xyz_N"]), abs_tol=2e-5), "D54 XYZ MAE")
    if stage == "R1":
        require(PUBLISHED[job] in RELEASES and RELEASES[PUBLISHED[job]] == model, "D54 release weight")
        delta = table(branch.read(folder+"dev2_delta.tsv"))
        old = table(branch.read("reports/dev2/r1/tasks.tsv"))
        reference = {(r["task"], r["window"]): r for r in old if r["group"] == job}
        metrics = ["J1_deg", "J2_deg", "J3_deg", "J4_deg", "finger_mm", "xyz_N", "Fz_N"]
        require(len(delta) == len(rows)*7 and {(r["task"], r["window"], r["metric"]) for r in delta}
                == {(t, w, k) for t, w in rows for k in metrics}, "D54 delta shape")
        maxima = dict.fromkeys(metrics, 0)
        for r in delta:
            idx, k = (r["task"], r["window"]), r["metric"]
            a, b = float(reference[idx][k]), float(rows[idx][k])
            require(float(r["dev2"]) == a and float(r["d54"]) == b and
                    math.isclose(float(r["delta"]), b-a, abs_tol=1e-12), "D54 numerical delta")
            maxima[k] = max(maxima[k], abs(b-a))
        require(maxima == meta["dev2_max_abs_delta"], "D54 peak deltas")
        fields.update(release_comparison(branch, folder, job, rows, meta))
    if local:
        original = lambda filename: file_at(local, filename).read_bytes()
        require(zero(decode(original("exit.json"))["exit_code"]), "D54 raw eval exit")
        if v == "ema":
            require(sha(original("evaluation-only.yaml")) == fields["eval_config_sha256"], "D54 EMA YAML")
        require((b"Using EMA parameters" in original("console.log")) == (v == "ema"), "D54 EMA log")
        scores = verify_result(original(spec["group"]+"_eval.json"), h, spec)
        verify_windows(windows, spec, scores)
        for row in ids:
            name = f"{spec['group']}_rollouts/{row['task']}_rollout.npz"
            require(sha(original(name)) == row["rollout_sha256"], "D54 raw trajectory")
    return dict(**fields, json_sha256=h, file=folder+"tasks.tsv", tasks=[r["task"] for r in ids],
                tasks_sha256=sha(branch.read(folder+"tasks.tsv")), content_sha256=sha(canonical(rows_to_list(rows))),
                summary_sha256=sha(branch.read(folder+"result.json")), original_files_verified=bool(local),
                exit_code=meta["evaluation_exit_code"], dev2_max_abs_delta=meta.get("dev2_max_abs_delta"))


def rows_to_list(rows):
    return [rows[k] for k in sorted(rows)]


def check_progress(branch, code, settings):
    prefix = ROOT+"r2/"+code+"/"
    if prefix+"progress.json" not in branch.blobs:
        return None
    doc = branch.json(prefix+"progress.json")
    epoch = doc["epoch"]
    require(type(epoch) is int and 0 <= epoch < settings["epochs"] and
            doc["events"]+doc["missing_train_events"] == epoch+1 and doc["events"] > 0,
            "D54 event count")
    require(doc["all_logged_train_finite"] is True and math.isfinite(doc["train_loss"]), "D54 training scalars")
    def horizon(step):
        for edge, window in zip(settings.get("curriculum_epochs", []), settings.get("curriculum_steps", [])):
            if step < edge:
                return window
        return settings["rollout_steps"]
    require(doc["current_window"] == horizon(epoch) and
            all(horizon(first) == int(size) for size, first in doc["first_logged_epoch_per_window"].items()),
            "D54 curriculum")
    if prefix+"milestones.tsv" in branch.blobs:
        rows = table(branch.read(prefix+"milestones.tsv"))
        require(all(int(r["window"]) == horizon(int(r["epoch"])) and
                    math.isfinite(float(r["Loss/Train_Total"])) for r in rows), "D54 milestone history")
        if int(rows[-1]["epoch"]) == epoch:
            require(float(rows[-1]["Loss/Train_Total"]) == doc["train_loss"], "D54 milestone loss")
    return doc


def check_job(branch, code, manifests, configs, local):
    m = manifests[code]
    job = CODES[code]
    s = JOBS[job]
    cfg = configs[code]["settings"]
    parent = PARENTS.get(s["parent"])
    run = m["run_id"]
    expected = dict(platform="D54", code=code, chain=s["id"], job=job, upstream_commit=REV,
                    config_sha256=s["config_sha256"], dataset_sha256=s["split_sha256"], parent=parent,
                    selection_rule="best_test", parameter_variant="ema" if code == "W3" else "raw",
                    seed=s["seed"], max_epochs=cfg["epochs"], batch=cfg["batch_size"],
                    argv=["bash", "scripts/train_"+job+".sh", "0"])
    require(canonical({k: m[k] for k in expected}) == canonical(expected), "D54 manifest " + code)
    require(re.fullmatch("[0-9a-f]{40}", m["git"]) and is_hash(m["environment_sha256"]),
            "D54 project/environment ID")
    require(git(PROJECT, "merge-base", branch.commit, m["git"]) == m["git"], "D54 run commit")
    require(m["environment_sha256"] == sha(branch.read(ROOT+"r0/requirements.txt")), "D54 dependency hash")
    state = m["status"]
    require(state in LABELS and state != "pending", "D54 state")
    if run:
        require(re.fullmatch(code+"-"+job+"-[A-Za-z0-9_-]+", run), "D54 run ID")
    else:
        require(state in ("blocked_parent", "blocked_diagnostic", "failed"), "D54 missing run ID")
    if m.get("training_started"):
        expected_root = "runs/"+run+"/code/NeuralActuator"
        require(m["training_path"] == expected_root and m["output_path"] == expected_root+"/outputs",
                "D54 run paths")
    if parent is None:
        require(m["parent_checkpoint_sha256"] is None and not m.get("parent_run_id"), "D54 scratch parent")
    elif state in ("training", "evaluating", "evaluation_incomplete", "complete"):
        prev = manifests[parent]
        require(prev["training_verified"] is True and zero(prev["training_exit_code"])
                and is_hash(prev["checkpoint_sha256"]) and prev["checkpoint_sha256"] == m["parent_checkpoint_sha256"]
                and m["parent_run_id"] == prev["run_id"], "D54 parent link")
    folder = ROOT+"r2/"+code+"/"
    entry = dict(job=job, code=code, state=LABELS[state], reported=state, run=run, git=m["git"],
                 config_sha256=m["config_sha256"], split_sha256=m["dataset_sha256"], seed=m["seed"],
                 environment_sha256=m["environment_sha256"], argv=m["argv"], batch=m["batch"],
                 max_epochs=m["max_epochs"], parameter_variant=m["parameter_variant"],
                 train_exit=m["training_exit_code"], eval_exit=m["evaluation_exit_code"],
                 model_sha256=m["checkpoint_sha256"], parent_sha256=m["parent_checkpoint_sha256"],
                 path=folder+"manifest.json", started=m.get("training_started"), finished=m.get("finished"),
                 progress=check_progress(branch, code, cfg), results={}, original_files_verified=False)
    if folder+"sampled_peaks.json" in branch.blobs:
        entry["training_peaks"] = branch.json(folder+"sampled_peaks.json")["all"]
        require(entry["training_peaks"]["card_mib"] >= entry["training_peaks"]["process_mib"] >= 0,
                "D54 training peak")
    if state != "complete":
        if state in ("preparing", "training"):
            require(entry["train_exit"] is None and entry["eval_exit"] is None and
                    m["checkpoint_sha256"] is None and not m["training_verified"], "D54 incomplete state")
        return entry
    require(m["training_verified"] is True and zero(entry["train_exit"]) and zero(entry["eval_exit"])
            and m["stop_reason"] in ("budget", "author_early_stop") and
            m["checkpoint_file"] == "code/NeuralActuator/"+s["model"]
            and is_hash(m["checkpoint_sha256"]) and m["checkpoint_sha256"] not in RELEASES.values()
            and m["metrics_file"] == folder+m["parameter_variant"]+"/tasks.tsv"
            and not m.get("failed_variants"), "D54 terminal metadata")
    progress = entry["progress"]
    require(progress and progress["epoch"] == m["epoch"] == m["training_summary"]["epoch"] and
            progress["missing_train_events"] == 0 and
            (m["stop_reason"] != "budget" or progress["epoch"]+1 == cfg["epochs"]), "D54 final progress")
    ck = unique((r["role"], r) for r in table(branch.read(folder+"checkpoints.tsv")))
    selected = ck["best_test"]
    require(selected["status"] == "verified" and selected["sha256"] == m["checkpoint_sha256"] and
            selected["file"] == s["model"].split("/")[-1] and selected["raw"] == selected["ema"] == "True"
            and int(selected["parameters"]) > 0 and ck["final"]["sha256"] == ck["log_last"]["sha256"],
            "D54 model metadata")
    if cfg.get("normalize_features"):
        require(is_hash(selected["normalization_sha256"]), "D54 missing normalization")
    work = None
    if local:
        work = local.resolve()/"runs"/run
        require(work == work.resolve(), "D54 linked run")
        src = work/"code/NeuralActuator"
        require(zero(decode(file_at(work, "exit.json").read_bytes())["exit_code"])
                and sha(file_at(work, m["checkpoint_file"]).read_bytes()) == m["checkpoint_sha256"]
                and sha(file_at(work, "original.yaml").read_bytes()) == m["config_sha256"]
                and sha(file_at(work, "dependencies.txt").read_bytes()) == m["environment_sha256"]
                and sha(file_at(src, "configs/"+job+".yaml").read_bytes()) == m["config_sha256"]
                and sha(file_at(src, m["argv"][1]).read_bytes()) == s["train_script_sha256"]
                and git(src, "rev-parse", "HEAD") == REV, "D54 raw job")
        if parent:
            require(sha(file_at(src, s["parent"]).read_bytes()) == m["parent_checkpoint_sha256"],
                    "D54 raw parent")
    require(set(m["evaluation"]) == {"raw", "ema"}, "D54 parameter tracks")
    for v, result in m["evaluation"].items():
        require(zero(result["exit_code"]) and result["status"] == "verified", "D54 evaluation state")
        eval_root = work/"evaluation"/v if work else None
        entry["results"][job+"/"+v] = check_evaluation(branch, folder+v+"/", job, v,
                                                     entry["model_sha256"], eval_root)
    entry["original_files_verified"] = bool(local)
    return entry


def inspect_d54(branch, local=None):
    """Keep observations separate until actual manifests and both tracks close successfully."""
    files = branch.blobs
    jobs = branch.json(ROOT+"r0/jobs.json")
    out = dict(script_findings=script_warnings(branch), release_trees=None, release_evaluations={},
               diagnostics=[], dispatch=None, jobs={}, queue_exit=None, reported_status=None, issues=[])
    out["environment"] = environment(branch)
    daily = "daily/2026-12-11-server96.md"
    if daily in files:
        match = re.search(r"(\d\d:\d\d:\d\d) 开始 W1 形状预检", branch.read(daily).decode())
        if match:
            out["daily_diagnostic_start"] = dict(path=daily, job="weight_all",
                                                 at="2026-12-11T"+match[1]+"+08:00", eligible_for_r2=False)
    weights = ROOT + "r0/weight_contents.tsv"
    if daily in files:
        match = re.search(r"(\d\d:\d\d:\d\d) 起执行 S1（force_sensor", branch.read(daily).decode())
        if match:
            out["daily_sensor_diagnostic_start"] = dict(path=daily, job="force_sensor",
                                                        at="2026-12-11T"+match[1]+"+08:00", eligible_for_r2=False)
    if weights in files:
        trees = unique((row["name"], row) for row in table(branch.read(weights)))
        h = sha(canonical(trees))
        require(h == "f580c78efe5d6fe65110adb62533e2ae2eaec17fdc3688b23f973c410e004722", "D54 parameter trees")
        out["release_trees"] = dict(files=len(trees), parameter_trees=len(trees)*2, path=weights,
                                    canonical_sha256=h, compared_to="reports/personal/crosscheck/release_trees.json")
    for job, name in PUBLISHED.items():
        folder = ROOT+"r1/"+job+"/"
        if folder+"result.json" in files:
            out["release_evaluations"][job] = check_evaluation(branch, folder, job, "release", RELEASES[name])
    for folder in sorted({p.split("/")[3] for p in files if p.startswith(ROOT+"diagnostic/")}):
        out["diagnostics"].append(diagnostics(branch, folder))
    out["diagnostics"].sort(key=lambda row: row.get("started", row.get("at","")))
    if ROOT+"r0/recheck.json" in files:
        before, after = (branch.json(ROOT+"r0/"+f+".json") for f in ("verified", "recheck"))
        begin, end = before.pop("at"), after.pop("at")
        require(begin <= end and before == after, "D54 R0 recheck")
        out["recheck"] = dict(at=end, csv_sha256=after["csv_sha256"], source_sha256=after["source_sha256"])
    if ROOT+"dispatch.json" in files:
        d = branch.json(ROOT+"dispatch.json")
        require("recheck" in out and d["at"] >= out["recheck"]["at"], "D54 launch without recheck")
        for code in ("W1","S1"):
            match = [r for r in out["diagnostics"] if r["job"] == CODES[code] and "at" in r]
            require(match and match[-1]["at"] <= d["at"] and d["diagnostic_peaks"][code] ==
                    branch.json(ROOT+"diagnostic/"+match[-1]["directory"]+"/peak.json"),
                    "D54 dispatch peak mismatch")
        require(d["external"] == ["R2-M"] and d["priority"] == ORDERS and d["concurrent_gpu_training"] == 1,
                "D54 queue scope")
        out["dispatch"] = dict(at=d["at"], priority=d["priority"], external=d["external"])
    codes = {p.split("/")[3] for p in files if p.startswith(ROOT+"r2/")}
    require(codes <= set(ORDERS), "D54 extra R2 job")
    manifests = {c: branch.json(ROOT+"r2/"+c+"/manifest.json") for c in codes}
    seen = set()
    for c in ORDERS:
        if c in manifests:
            observed = check_job(branch, c, manifests, jobs, local)
            if observed["run"]:
                require(observed["run"] not in seen, "D54 repeated run ID")
                seen.add(observed["run"])
            out["jobs"][c] = observed
    if ROOT+"status.tsv" in files:
        rows = unique((x["code"], x) for x in table(branch.read(ROOT+"status.tsv")))
        require(set(rows) == set(ORDERS), "D54 status scope")
        out["reported_status"] = {k: row["status"] for k, row in rows.items()}
        for c, row in rows.items():
            require(row["job"] == CODES[c] and row["status"] in LABELS, "D54 status identity")
            item = manifests.get(c, {})
            if row["status"] != item.get("status", "pending"):
                out["issues"].append(c+" 状态表与清单不同步")
            mapping = dict(run_id="run_id", training_exit="training_exit_code",
                           evaluation_exit="evaluation_exit_code", started="training_started",
                           checkpoint_sha256="checkpoint_sha256", metrics="metrics_file")
            expected = {k: str(item[x]) if item.get(x) is not None else "NA" for k,x in mapping.items()}
            progress = out["jobs"].get(c, {}).get("progress") or {}
            for k, field in dict(epoch="epoch", events="events", window="current_window",
                                 last_test="last_test_epoch").items():
                expected[k] = str(progress[field]) if progress.get(field) is not None else "NA"
            if any(row[k] != value for k, value in expected.items()):
                out["issues"].append(c+" 运行编号、时间或退出状态与清单不同步")
    candidates = []
    if ROOT+"server_queue_exit.json" in files:
        q = branch.json(ROOT+"server_queue_exit.json")
        statuses = {k: x["status"] for k, x in manifests.items()}
        require(q["outside"] == "R2-M" and set(statuses) == set(ORDERS) and q["statuses"] == statuses
                and q["verified"] == sum(v == "complete" for v in statuses.values()), "D54 queue exit")
        out["queue_exit"] = q
        if q["verified"] == len(ORDERS) and not out["issues"]:
            if local:
                require(file_at(local.resolve(), "state/queue.exit").read_text().strip() == "0",
                        "D54 queue process exit")
            for chain, names in CHAINS.items():
                if chain == "motor":
                    continue
                parts = [out["jobs"][JOBS[n]["server_code"]] for n in names]
                candidates.append(dict(platform="server96", commit=branch.commit, chain=chain,
                    run="+".join(item["run"] for item in parts), path=parts[0]["path"],
                    runs={item["job"]:item["run"] for item in parts}, status=dict(
                        train_exit=parts[0]["train_exit"], eval_exit=parts[0]["eval_exit"],
                        queue_exit=0, event_source="D54 verified statuses and queue96.py normal branch"),
                    public_verified=True, original_files_verified=bool(local),
                    state="已运行待验收，缺模型或运行原件" if not local else "已经验收（仅 R2 证据）",
                    models={JOBS[item["job"]]["model"]:item["model_sha256"] for item in parts},
                    results={k:v for item in parts for k,v in item["results"].items()}))
    return out, candidates


def release_comparison(branch, folder, job, rows, meta):
    paper = "5" if job == "weight_all" else "4"
    ref = branch.read("reports/dev2/r1/paper_cells.tsv")
    require(sha(ref) == "6e37455850d9e90500c8cee5c8a80930d31eb0f78afa8faa29ac6fa17b3b6bb3",
            "D54 paper reference changed")
    reference = {(r["task"], r["window"], r["metric"]): r["published"]
                 for r in table(ref) if r["table"] == paper}
    cells = table(branch.read(folder+"paper.tsv"))
    require(len(cells) == len(reference) == meta["paper_cells"] and
            {(r["task"], r["window"], r["metric"]) for r in cells} == set(reference),
            "D54 paper cell count")
    hits = 0
    for r in cells:
        t, w, k = r["task"], r["window"], r["metric"]
        printed = reference[t, w, k]
        value = float(rows[t, w][k])
        tol = .5 * 10**(-len(printed.partition(".")[2]))
        diff = value - float(printed)
        ok = abs(diff) <= tol + 1e-9
        require(r["table"] == paper and r["paper"] == printed and float(r["d54"]) == value and
                math.isclose(float(r["delta"]), diff, abs_tol=1e-12) and float(r["half_digit"]) == tol
                and r["status"] == ("within_display_precision" if ok else "different"), "D54 paper delta")
        hits += int(ok)
    require(hits == meta["within_display_precision"] and meta["unavailable"] == 0, "D54 paper agreement")
    gates = table(branch.read(folder + "gate_windows.tsv"))
    by = unique(((r["task"],r["window"]), r) for r in gates if r["task"] != "POOL")
    require(set(by) == set(rows), "D54 gate windows")
    fields = ["tp", "tn", "fp", "fn"]
    for k, r in by.items():
        require(sum(int(r[f]) for f in fields) == int(rows[k]["n"]) and
                int(r["tp"])+int(r["fn"]) == int(rows[k]["positive_frames"]), "D54 gate count")
    pools = {}
    for r in gates:
        if r["task"] != "POOL":
            continue
        subset = r["subset"]
        observed = {f: int(r[f]) for f in fields}
        require(observed == {f: sum(int(b[f]) for (task, w), b in by.items() if w == "full" and
                                   subset in ("all", b["subset"])) for f in fields}, "D54 gate confusion")
        pools[subset] = observed
    groups = {}
    for row in table(branch.read(folder+"means.tsv")):
        subgroup, win = row["subset"], row["window"]
        parts = [cell for k, cell in rows.items() if k[1] == win and subgroup in ("all",by[k]["subset"])]
        require(len(parts) == int(row["tasks"]) and sum(int(r["n"]) for r in parts) == int(row["steps"]),
                "D54 aggregate membership")
        for metric in ("arm_deg", "finger_mm", "xyz_N", "Fz_N"):
            require(math.isclose(float(row[metric]), sum(float(r[metric]) for r in parts)/len(parts),
                                 abs_tol=1e-10), "D54 aggregate metric")
        groups.setdefault(subgroup, {})[win] = float(row["xyz_N"])
    return dict(table=paper, paper_cells=len(cells), within_display_precision=hits,
                dev2_cells=len(rows)*7, full_gate=pools, group_force_N=groups)


def environment(branch):
    prefix = ROOT+"r0/"
    if prefix + "gpu.json" not in branch.blobs:
        return None
    gpu, egl, host = (branch.json(prefix+f+".json") for f in ("gpu", "egl", "resources"))
    versions = {k.lower().replace("_","-"):v for k,v in
                (line.split("==",1) for line in branch.read(prefix+"requirements.txt").decode().splitlines()
                 if "==" in line)}
    require(all(versions.get(k) == v for k, v in gpu["dependencies"].items()), "D54 package lock")
    require(gpu["backend"] == "gpu" and gpu["device"] == host["gpu"] and
            gpu["operation"] == "jit float32 1024x1024 dot + block_until_ready"
            and egl["RENDERER"].startswith(gpu["device"]) and egl["backend"] == "egl"
            and egl["shape"] == [240, 384, 3] and egl["std"] > 0, "D54 CUDA/EGL record")
    return dict(at=gpu["at"], device=gpu["device"], python=gpu["python"],
                jax=gpu["dependencies"]["jax"], mujoco=egl["mujoco"], cuda=gpu["pjrt"],
                total_MiB=host["total_mib"], egl_shape=egl["shape"], package_versions_checked=len(gpu["dependencies"]))

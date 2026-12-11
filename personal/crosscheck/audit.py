"""Read Git objects and optionally read original run folders. Never modify either.

stdout is the sole report destination. See reports/personal/crosscheck/README.md.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

from protocol import CHAINS, CODES, PROJECT, REV, canonical, file_at, git, require, sha
from evidence import (PROTOCOL, JOBS, LOCK, decode, inspect_run, is_hash,
                      queue_status, verify_entries, verify_files)
from history import check_motor, check_public, check_weight_stop, check_personal_files, direct_checks, check_extra
from server96 import check_manifest
from d54_runs import inspect_d54
from dev2_pm import check_pm

REFS = {"main": "main", "dev2": "codex/dev2-native-20261210",
        "server96": "codex/server96-original-reproduction", "personal": "codex/personal-offline-reproduction"}
BASE = {"main": "reports/phase1", "dev2": "reports/dev2", "server96": "reports/server96",
        "personal": "reports/personal"}
FAILURES = (KeyError, IndexError, ValueError, TypeError, OSError, subprocess.CalledProcessError,
            csv.Error, OverflowError, AttributeError)


class Snapshot:
    """Resolve once. Read regular blobs by object ID, not by checkout paths or remote scripts."""
    def __init__(self, key, commit):
        self.platform = "personal" if key == "main" else key
        self.key = key
        self.commit = commit
        self.blobs = {}
        listing = git(PROJECT, "ls-tree", "-rlz", commit)
        for item in listing.rstrip("\0").split("\0"):
            meta, name = item.split("\t", 1)
            mode, kind, oid, size = meta.split()
            if kind == "blob" and mode in ("100644", "100755"):
                self.blobs[name] = oid, int(size)
        self.date = git(PROJECT, "show", "-s", "--format=%cI", commit)

    def read(self, name):
        require(name in self.blobs, "missing regular blob " + name)
        oid, size = self.blobs[name]
        require(0 < size < 16_000_000, "invalid report size")
        return subprocess.check_output(["git", "--no-replace-objects", "-C", str(PROJECT),
                                        "cat-file", "blob", oid], stderr=subprocess.DEVNULL)

    def json(self, name):
        return decode(self.read(name))


def check_proof(proof, platform, chain, entries, digest, results, history):
    require(proof["platform"] == platform == JOBS[CHAINS[chain][0]]["platform"] and
            proof["chain"] == chain and proof["upstream"] == REV, "wrong host/chain/code")
    require(proof["dataset_sha256"] == PROTOCOL["dataset_sha256"] and proof["split_sha256"] ==
            {j: JOBS[j]["split_sha256"] for j in CHAINS[chain]}, "wrong dataset/split")
    run, queue = proof["run"], proof["queue"]
    require(re.fullmatch("NA-R2-" + chain + r"-[A-Za-z0-9_-]+", run) and
            re.fullmatch(r"(?:motor-)?queue-[A-Za-z0-9_-]+", queue), "run ID")
    for previous in history:
        if previous["train_exit"] not in (0, None):
            require(run != previous["run"] and queue != previous["queue"], "historical failure")
        if previous["chain"] == chain == "motor":
            require(run == previous["run"] and queue == previous["queue"], "unapproved repeated J3 training")
    status = queue_status(("\n".join(proof["events"])+"\n").encode(), proof["order"], chain)
    require(canonical(proof["status"]) == canonical(status), "exit mismatch")
    require(proof["checksums"]["checkpoints"] == digest and
            all(is_hash(proof["checksums"][k]) for k in ["training", "produced", "evaluation"]),
            "training or evaluation receipts")
    require(set(proof["termination"]) == set(CHAINS[chain]) and
            all(v in ("early_stop", "normal_exit") for v in proof["termination"].values()), "termination")
    models = verify_entries(entries, chain)
    observed = proof["observed_models"]
    require(set(observed) == set(models) and all(
            observed[k]["sha256"] == h and type(observed[k]["bytes"]) is int and observed[k]["bytes"] > 0
            for k, h in models.items()), "missing model observation")
    require(canonical(proof["results"]) == canonical(results), "evaluation file hashes or task list")
    return status


def candidate(branch, folder, host_root, history):
    name = folder.rsplit("/", 1)[-1]
    declared = next((chain for chain in CHAINS if name in ("R2-"+chain, CODES[chain])), None)
    record = dict(platform=branch.platform, commit=branch.commit, path=folder, chain=declared,
                  public_verified=False, original_files_verified=False, state="训练清单缺失或不完整")
    read = lambda name: branch.read(folder + "/" + name)
    try:
        checkpoints = read("checkpoints.json")
        entries = decode(checkpoints)
        chain = JOBS[entries[0]["job"]]["chain"]
        require(declared is None or declared == chain, "chain directory mismatch")
        record["chain"] = chain
        record["state"] = "模型或训练信息缺失或不一致"
        require(JOBS[CHAINS[chain][0]]["platform"] == branch.platform, "wrong training host")
        models = verify_entries(entries, chain)
        record["checkpoints_sha256"] = sha(checkpoints)
        record["state"] = "评估不完整或不一致"
        results = verify_files(read, entries)
        record["results"] = results
        record["state"] = "训练或评估退出凭据不足"
        proof = decode(read("run-proof.json"))
        status = check_proof(proof, branch.platform, chain, entries, sha(checkpoints), results, history)
        record.update(run=proof["run"], queue=proof["queue"], public_verified=True, status=status,
                      models=models, results=results, termination=proof["termination"])
        record["state"] = "已运行待验收，缺模型或运行原件"
        if host_root is None:
            record["reason"] = "未挂载原始模型与运行目录，公开摘要仅供复查"
        else:
            measured = inspect_run(host_root, branch.platform, proof["queue"], proof["run"], chain)
            require(canonical(proof) == canonical(measured), "original files disagree with public proof")
            record["original_files_verified"] = True
            record["state"] = "已经验收（仅 R2 证据）"
    except FAILURES as exc:
        record["reason"] = message(exc)
    return record


def message(exc):
    if isinstance(exc, (OSError, subprocess.CalledProcessError)):
        return type(exc).__name__  # do not publish host paths
    return type(exc).__name__ + " " + str(exc)[:150]


def summarize(candidates, errors, history, server=None):
    """A repeated run or same JSON in multiple places cannot contribute more than once."""
    blocked = set()
    seen = {}
    repeats = []
    for c in candidates:
        status = c.get("status", {})
        terminated = all(type(status.get(k)) is int and status[k] == 0
                         for k in ("train_exit", "eval_exit", "queue_exit"))
        if not c["public_verified"] or not terminated:
            errors.append(c["path"] + " · " + c.get("reason", "incomplete"))
            if c["chain"]:
                blocked.add(c["chain"])
            continue
        keys = [("chain", c["chain"]), ("run", c["run"])]
        keys += [("model", h) for h in c["models"].values()]
        keys += [("result", r["json_sha256"]) for r in c["results"].values()]
        keys += [("content", r["content_sha256"]) for r in c["results"].values()]
        for key in keys:
            if key in seen:
                first = seen[key]
                blocked.update([first["chain"], c["chain"]])
                repeats.append(dict(kind=key[0], key=key[1], first=first["path"], second=c["path"]))
            seen[key] = c
    chains = []
    jobs = []
    for chain, group in CHAINS.items():
        found = [c for c in candidates if c["chain"] == chain]
        public = len(found) == 1 and chain not in blocked and found[0]["public_verified"]
        verified = public and found[0]["original_files_verified"]
        current = found[0] if public else None
        state = ("已经验收（仅 R2 证据）" if verified else "已运行待验收" if public else
                 "证据冲突或不全" if found else "未见正式训练结果")
        if not found and server and chain != "motor":
            state = "输入已核验，未见正式训练记录"
        if len(found) == 1 and not verified:
            state = found[0].get("state", state)
        if chain in blocked and any(c["public_verified"] for c in found):
            state = "重复或冲突，未计入"
        observations = [h for h in history if h["chain"] == chain]
        if not found and observations:
            if chain == "motor":
                state = "训练中（历史快照）"
            elif chain == "weight":
                state = "两次历史失败，服务器输入已核验，未见正式训练记录" if server else "历史运行失败，未见服务器正式结果"
        activity = (server or {}).get("activity", {})
        d54 = activity.get("jobs", {})
        reported = activity.get("reported_status") or {}
        if chain != "motor" and not found:
            parts = [d54[JOBS[n]["server_code"]] for n in group if JOBS[n]["server_code"] in d54]
            if parts:
                state = "、".join(a["code"]+" "+a["state"] for a in parts)
            elif all(reported.get(JOBS[n]["server_code"]) == "pending" for n in group):
                state = "待执行（已列入队列）"
        chains.append(dict(id=CODES[chain], chain=chain, platform=JOBS[group[0]]["platform"],
                           state=state, public_verified=public, original_files_verified=verified,
                           expected_jobs=len(group), expected_evaluations=len(group)*2,
                           verified_jobs=len(group) if verified else 0))
        for job in group:
            spec = JOBS[job]
            fallback = "输入已核验，未见正式训练记录" if server and chain != "motor" else "未见正式训练结果"
            item = dict(id=CODES[chain], chain=chain, job=job, platform=spec["platform"],
                        server_code=spec["server_code"],
                        state=state if found or any(x["job"] == job for x in observations) else fallback,
                        parent=spec["parent"], selection=spec["selection"],
                        config_sha256=spec["config_sha256"], split_sha256=spec["split_sha256"],
                        expected_tasks_per_track=len(spec["tasks"]), verified=verified,
                        commit=None, run=None, train_exit=None, eval_exit=None, model_sha256=None,
                        parent_sha256=None, raw_tasks=None, ema_tasks=None, raw_result_sha256=None,
                        ema_result_sha256=None)
            code = spec["server_code"]
            if chain == "motor" and not found and observations:
                item.update(run=observations[-1]["run"], commit=observations[-1]["commit"])
            if code in d54 and not found:
                observed = d54[code]
                item.update(commit=server["commit"], run=observed["run"], state=observed["state"],
                            train_exit=observed["train_exit"], eval_exit=observed["eval_exit"],
                            model_sha256=observed["model_sha256"], parent_sha256=observed["parent_sha256"])
                for track in ("raw", "ema"):
                    r = observed["results"].get(f"{job}/{track}")
                    if r:
                        item[track+"_tasks"] = len(r["tasks"])
                        item[track+"_result_sha256"] = r["json_sha256"]
            elif reported.get(code) == "pending" and not found:
                item["state"] = "待执行（已列入队列）"
            if current:
                item.update(commit=current["commit"], run=current.get("runs", {}).get(job, current["run"]),
                            train_exit=current["status"]["train_exit"], eval_exit=current["status"]["eval_exit"],
                            model_sha256=current["models"][spec["model"]],
                            parent_sha256=current["models"].get(spec["parent"]))
                for track in ("raw", "ema"):
                    result = current["results"][f"{job}/{track}"]
                    item[track+"_tasks"] = len(result["tasks"])
                    item[track+"_result_sha256"] = result["json_sha256"]
            jobs.append(item)
    verified = sum(int(c["original_files_verified"]) for c in chains)
    return dict(verified_chains=verified, expected_chains=len(CHAINS),
                public_chains=sum(int(c["public_verified"]) for c in chains),
                verified_jobs=sum(int(j["verified"]) for j in jobs), expected_jobs=len(JOBS),
                expected_evaluations=len(JOBS)*2,
                expected_task_evaluations=sum(len(s["tasks"])*2 for s in JOBS.values()),
                all_r2_verified=verified == len(CHAINS) and not errors and not repeats,
                chains=chains, jobs=jobs, repeated_formal_evidence=repeats)


def audit(roots, pinned, local_r3r=None):
    remote = {}
    for row in git(PROJECT, "for-each-ref", "--format=%(refname) %(objectname)", "refs/remotes/origin/").splitlines():
        k, v = row.split()
        remote[k.removeprefix("refs/remotes/origin/")] = v
    branches, refs, errors, history, r1, candidates = [], [], [], [], [], []
    server, personal_files, direct, extra = None, None, [], None
    for key, ref in REFS.items():
        oid = pinned.get(key, remote.get(ref))
        if oid == "absent":
            oid = None
        item = dict(branch=ref, commit=oid, committed_at=None, present=oid is not None)
        refs.append(item)
        if not oid:
            if key in ("main", "dev2"):
                errors.append("missing input ref " + ref)
            continue
        require(re.fullmatch(r"[0-9a-f]{40}", oid), "invalid commit")
        b = Snapshot(key, oid)
        item["committed_at"] = b.date
        branches.append(b)
        if key == "server96":
            try:
                server = check_manifest(b)
            except FAILURES as exc:
                errors.append("server96/R0 · " + message(exc))
            if server:
                try:
                    activity, official = inspect_d54(b, roots.get("server96"))
                    server["activity"] = activity
                    candidates.extend(official)
                    errors.extend(activity["issues"])
                except FAILURES as exc:
                    errors.append("server96/activity · " + message(exc))
        if key == "main" and "personal" in roots:
            try:
                personal_files = check_personal_files(b, roots["personal"])
            except FAILURES as exc:
                errors.append("main/local · " + message(exc))
        if key in ("main", "dev2"):
            checks = [(r1, lambda x: check_public(x, BASE[key])), (history, lambda x: check_weight_stop(x, roots.get(x.platform)))]
            checks.append((direct, lambda x: direct_checks(x, roots.get(x.platform))))
            if key == "dev2":
                checks.append((history, lambda x: check_pm(x, check_motor(x))))
            for dest, fn in checks:
                try:
                    dest.append(fn(b))
                except FAILURES as exc:
                    errors.append(key + "/" + fn.__name__ + " · " + message(exc))
    try:
        if local_r3r:
            pub = PROJECT / "reports/personal/r3r"
            extra = check_extra(lambda name: file_at(pub, name).read_bytes(), None, local_r3r)
            for b in branches:
                if b.key == "personal" and "reports/personal/r3r/run.json" in b.blobs:
                    published = check_extra(lambda name: b.read("reports/personal/r3r/" + name), b.commit)
                    require(extra["sha256"] == published["sha256"], "R3-R recorded run mismatch")
                    files = {name.split("/")[-1]: sha(b.read(name)) for name in b.blobs
                             if name.startswith("reports/personal/r3r/") and name.endswith((".json",".tsv",".txt"))}
                    require(files and all(sha(file_at(pub, name).read_bytes()) == h for name,h in files.items()),
                            "R3-R local files differ from Git")
                    extra.update(input="Git+local", commit=b.commit, matched_files=len(files))
        else:
            for b in branches:
                if b.key == "personal" and "reports/personal/r3r/run.json" in b.blobs:
                    extra = check_extra(lambda name: b.read("reports/personal/r3r/" + name), b.commit)
    except FAILURES as exc:
        errors.append("personal/R3-R · " + message(exc))
    for b in branches:
        # Skip files inherited from other hosts. Detect partial exports even without checkpoints.
        folders = set()
        prefix = BASE[b.key] + "/"
        for name in b.blobs:
            if not name.startswith(prefix):
                continue
            if name.endswith(("/checkpoints.json", "/run-proof.json")):
                folders.add(name.rsplit("/", 1)[0])
            if name.startswith(prefix + "results/R2-"):
                folders.add(prefix + "results/" + name[len(prefix+"results/"):].split("/")[0])
        for folder in sorted(folders):
            candidates.append(candidate(b, folder, roots.get(b.platform), history))
    attempts = {}
    for item in history + candidates:
        if item.get("run") and item["chain"] and "runs" not in item:
            attempts.setdefault(item["chain"], set()).add(item["run"])
    for ob in (server or {}).get("activity", {}).get("jobs", {}).values():
        if ob["run"]:
            chain = JOBS[ob["job"]]["chain"]
            key = chain if ob["job"] == CHAINS[chain][0] else chain+"/"+ob["job"]
            attempts.setdefault(key, set()).add(ob["run"])
    repeated = {k: sorted(v) for k, v in attempts.items() if len(v) > 1}
    return dict(protocol_sha256=LOCK, upstream=REV, dataset_sha256=PROTOCOL["dataset_sha256"],
                refs=refs, server96_inputs=server, published_r1=r1, history=history,
                personal_files=personal_files, direct_r1d=direct, supplemental_r3r=extra, multiple_run_ids=repeated,
                formal_candidates=candidates, errors=errors, **summarize(candidates, errors, history, server))


def settings(items, choices, convert=str):
    args = {}
    for text in items:
        key, value = text.split("=", 1)
        require(key in choices and key not in args and value, "invalid platform/ref argument")
        args[key] = convert(value)
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", action="append", default=[], metavar="PLATFORM=R1_DIR",
                    help="read-only original R1 root containing run and queue folders")
    ap.add_argument("--pin", action="append", default=[], metavar="REF_KEY=COMMIT",
                    help="replay a previous immutable snapshot, or use absent for a missing branch")
    ap.add_argument("--inspect", nargs=4, metavar=("PLATFORM", "QUEUE_ID", "RUN_ID", "CHAIN"),
                    help="read original evidence and print the observed proof only for a completed run")
    ap.add_argument("--local-r3r", type=Path, metavar="WORK",
                    help="verify local reports/personal/r3r against original R3-R rollouts before publishing")
    ap.add_argument("--jobs", action="store_true", help="print the verified status TSV from an audit")
    options = ap.parse_args()
    roots = settings(options.runs, ("personal", "dev2", "server96"), Path)
    if options.inspect:
        platform, queue, run, chain = options.inspect
        require(platform in roots, "missing --runs for platform")
        proof = inspect_run(roots[platform], platform, queue, run, chain)
        print(json.dumps(proof, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    data = audit(roots, settings(options.pin, REFS), options.local_r3r)
    if options.jobs:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(data["jobs"][0]), delimiter="\t",
                                lineterminator="\n")
        writer.writeheader()
        for row in data["jobs"]:
            writer.writerow({k: "NA" if v is None else v for k, v in row.items()})
    else:
        print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if data["all_r2_verified"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FAILURES as exc:
        print(message(exc), file=sys.stderr)
        sys.exit(2)

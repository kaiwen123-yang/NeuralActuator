"""Read the unmodified author's repository. Emit the data contract on stdout only."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REV = "3926da3d8631fbe7d7f42ac6f6d116608a001d03"
PROJECT = Path(__file__).resolve().parents[2]
CHAINS = {
    "weight": ["weight_all", "weight_all_ft1", "weight_all_ft2", "no_load_no_gripper_ft"],
    "sensor": ["force_sensor"], "free": ["no_load_no_gripper", "no_load_with_gripper"],
    "motor": ["motor_condition"], "so101": ["so101_weight"],
    "franka": ["franka_lift_hold", "franka_lift_hold_ft1", "franka_lift_hold_ft2"],
    "subsets": ["lift_hold", "pick_place"], "so101_extended": ["so101_extended", "so101_extended_ft"],
}
CODES = dict(zip(CHAINS, ["R2-" + k for k in "WSFMOPUX"]))
R0_HASH = "029bcfb00eb3b2d6ec1858bda46065239969a786a065cd8b9eae030fcf8cc658"
WEIGHTS_HASH = "e3c359f373905e2b0e4ae9188e6e24eaf44af78b3b0bdaecec737b3fe84a6f0a"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(item):
    return json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def git(folder, *args):
    return subprocess.check_output(["git", "--no-replace-objects", "--no-optional-locks", "-C", str(folder), *args],
                                   stderr=subprocess.DEVNULL).decode().strip()


def file_at(root, name):
    path = root / name
    require(path.is_relative_to(root) and path.resolve() == path and path.is_file(),
            "missing or unsafe file: " + name)
    return path


def source_facts(src):
    """Hash actual CSV bytes and compare the author tree with the pinned Git objects."""
    src = src.resolve()
    require(git(src, "rev-parse", "HEAD") == REV, "upstream commit")
    require(not git(src, "diff", "--no-ext-diff", "--no-textconv", "--name-only", "HEAD", "--", "."),
            "modified upstream files")
    extra = git(src, "ls-files", "--others", "--", "configs", "data", "models", "scripts",
                "robot", "robot_so101", "robot_franka", "*.py")
    require(all("__pycache__/" in p and p.endswith(".pyc") for p in extra.splitlines()),
            "untracked source or input")
    known = {name: info.split()[-1] for info, name in
             (s.split("\t", 1) for s in git(src, "ls-tree", "-r", REV, ".").splitlines())}
    files, objects, blobs = {}, {}, {}
    rows = {}
    for name, expected in sorted(known.items()):
        if not name.startswith(("configs/", "data/", "scripts/", "models/", "robot")) and not (
                "/" not in name and name.endswith((".py", "requirements.txt"))):
            continue
        payload = file_at(src, name).read_bytes()
        require(hashlib.sha1(b"blob %d\0" % len(payload) + payload).hexdigest() == expected, "blob " + name)
        objects[name] = sha(payload)
        blobs[name] = expected
        if name.endswith(".csv"):
            files[name] = objects[name]
            rows[name] = len([r for r in payload.splitlines() if r.strip()]) - 1
    require(len(files) == 485, "CSV count")
    require(len(objects) == 643, "source file count")
    return files, rows, objects, blobs


def digest_pairs(files):
    return sha(canonical(sorted(files.items())))


def make(src):
    import yaml
    src = src.resolve()
    r0 = (PROJECT / "reports/phase1/r0/training.tsv").read_bytes()
    require(sha(r0) == R0_HASH, "reference R0")
    frozen = {x["job"]: x for x in csv.DictReader(r0.decode().splitlines(), delimiter="\t")}
    weights = (PROJECT / "weights.sha256").read_bytes()
    require(sha(weights) == WEIGHTS_HASH, "release weights")
    released = {name: digest for digest, name in (s.split() for s in weights.decode().splitlines())}
    files, rows, objects, blobs = source_facts(src)
    require(set(frozen) == set(sum(CHAINS.values(), [])) ==
            {p.stem for p in (src / "configs").glob("*.yaml")}, "16 jobs")
    jobs = {}
    for chain, names in CHAINS.items():
        for job in names:
            group = job.split("_ft")[0]
            script = "evaluate_actuator" + ("_franka" if group.startswith("franka") else
                                             "_so101" if group.startswith("so101") else "") + ".py"
            data = (src / f"configs/{job}.yaml").read_bytes()
            ev = (src / f"configs/{group}.yaml").read_bytes()
            cfg = yaml.safe_load(data)
            ecfg = yaml.safe_load(ev)
            require(not ecfg.get("use_ema_params") and cfg["ema_decay"] > 0, "unexpected variants")
            parent = cfg.get("resume_from")
            selector = "best_train" if job == "motor_condition" else "best_test"
            require(not parent or parent in {jobs[n]["model"] for n in names if n in jobs}, "parent")
            if "task_dirs" in cfg:
                def expand(part):
                    return [f for root in cfg["task_dirs"] for f in sorted(files)
                            if f.startswith(root + "/" + part + "/")]
                train, val = expand("train"), expand("validation")
                test = {"_".join(Path(f).parts[-4:-2]): f for f in expand("test")}
                require(cfg["task_dirs"] == ecfg["task_dirs"], "test dirs mismatch")
            else:
                train, val, test = cfg["datasets"], cfg["val_datasets"], cfg["test_datasets"]
                require(test == ecfg["test_datasets"], "test mismatch")
            ref = frozen[job]
            require([len(train), len(val), len(test)] == [int(ref[k]) for k in ("train", "val", "test")]
                    and (parent or "NA") == ref["parent"] and sha(data) == ref["sha256"], "R0 " + job)
            split = []
            for role, entries in [("train", enumerate(train)), ("validation", enumerate(val)),
                                  ("test", test.items()), ("train_eval", cfg.get("train_eval_datasets", {}).items())]:
                split.extend([role, key, path, files[path]] for key, path in entries)
            settings = {k: x for k, x in cfg.items()
                        if k not in ("datasets", "val_datasets", "test_datasets", "train_eval_datasets", "task_dirs")}
            local_code = "external-M" if chain == "motor" else CODES[chain][-1] + str(names.index(job)+1)
            tasks = {}
            for k, f in test.items():
                n = rows[f]
                n = int(n * (1 - ecfg.get("trim_end", 0))) - int(n * ecfg.get("trim_start", 0)) - 1
                tasks[k] = dict(source=f, n=n, csv_sha256=files[f])
            jobs[job] = dict(
                chain=chain, id=CODES[chain], server_code=local_code, platform="dev2" if chain == "motor" else "server96",
                config_sha256=sha(data), split_sha256=sha(canonical(split)), seed=cfg.get("seed", 0),
                settings_sha256=sha(canonical(settings)), train_script_sha256=objects[f"scripts/train_{job}.sh"],
                train_source_sha256=objects[script.replace("evaluate_actuator", "train_actuator_diffsim")],
                dynamics_sha256=objects[cfg["mjcf_path"]], parent=parent, model=f"outputs/{job}_params_{selector}.pkl", selection=selector,
                script=script, cli_sha256=sha((src / script).read_bytes()), group=group,
                eval_sha256=dict(raw=sha(ev), ema=sha(ev.rstrip() + b"\nuse_ema_params: true\n")),
                tasks=tasks, train=len(train), validation=len(val), force=cfg.get("force_loss_weight", 0) > 0)
    return dict(upstream=REV, dataset_sha256=digest_pairs(files), files=len(files),
                source_sha256=digest_pairs(objects), source_blob_sha256=digest_pairs(blobs),
                distinct_files=len(set(files.values())), releases=released, jobs=jobs)


if __name__ == "__main__":
    print(json.dumps(make(Path(sys.argv[1])), ensure_ascii=False, indent=2))

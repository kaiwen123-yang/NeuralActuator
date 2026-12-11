"""Read D54's manifests from a Git tree without importing or running its code."""
from collections import Counter
from protocol import REV, PROJECT, canonical, digest_pairs, git, require, sha
from evidence import JOBS, PROTOCOL, RELEASES, table, unique

BASE = "2466c99312829ede189e8458c14509305a47cda8"
ROOT = "reports/server96/"
ROLES = ("train", "validation", "test", "train_eval")
CODES = {spec["server_code"]: job for job, spec in JOBS.items()}
PARENTS = {spec["model"]: spec["server_code"] for spec in JOBS.values()}


def check_manifest(branch):
    path = ROOT + "r0/"
    doc = branch.json(path + "verified.json")
    files = table(branch.read(path + "files.tsv"))
    objects = unique((x["path"], x["sha256"]) for x in files)
    blobs = {x["path"]: x["git_blob"] for x in files}
    csvs = {k: v for k, v in objects.items() if k.endswith(".csv")}
    jobs = branch.json(path + "jobs.json")
    weights = table(branch.read(path + "weights.tsv"))
    require(doc["base"] == BASE and doc["upstream_commit"] == REV, "server96 source")
    require(doc["source_files"] == len(objects) == 643 and
            digest_pairs(objects) == PROTOCOL["source_sha256"] == doc["source_sha256"]
            and digest_pairs(blobs) == PROTOCOL["source_blob_sha256"], "server96 file list")
    require(len(csvs) == doc["csv_paths"] == 485 and len(set(csvs.values())) == doc["unique_csv"] == 474
            and doc["csv_sha256"] == PROTOCOL["dataset_sha256"] == digest_pairs(csvs), "server96 dataset")
    require(doc["weights"] == len(weights) == 11 and {r["file"]: r["sha256"] for r in weights} == RELEASES
            and sha(branch.read(path+"weights.tsv")) ==
            "158710573d42bdd1484f5788fd4f7d2bd86cd13f97d66fbcccf22a0030736814", "server96 weights")
    require(set(jobs) == set(CODES) and len(jobs) == doc["yaml"] == 16
            and doc["server_jobs"] == 15, "server96 configs")
    members = table(branch.read(path + "splits.tsv"))
    parts = {code: [] for code in jobs}
    for m in members:
        role, name, code, key = (m[key] for key in ("split", "path", "code", "key"))
        require(code in CODES and CODES[code] == m["job"] and role in ROLES and
                csvs.get(name) == m["sha256"], "server96 split member")
        if role in ("train", "validation"):
            require(str(int(key)) == key, "server96 split index")
            key = int(key)
        parts[code].append([role, key, name, m["sha256"]])
    verified = {}
    for code, job in CODES.items():
        entry = jobs[code]
        ref = JOBS[job]
        expected = dict(job=job, platform="D54" if code != "external-M" else "dev2", upstream_commit=REV,
                        config_sha256=ref["config_sha256"], parent=PARENTS.get(ref["parent"]), seed=ref["seed"],
                        train=ref["train"], val=ref["validation"], test=len(ref["tasks"]),
                        source_sha256=ref["train_source_sha256"], script_sha256=ref["train_script_sha256"],
                        dynamics_sha256=ref["dynamics_sha256"],
                        selection_rule=ref["selection"] if code != "external-M" else "external")
        require(canonical({k: entry.get(k) for k in expected}) == canonical(expected),
                "server96 job fields " + code)
        require(sha(canonical(entry["settings"])) == ref["settings_sha256"], "server96 settings " + code)
        require(sha(canonical(parts[code])) == entry["dataset_sha256"] == ref["split_sha256"],
                "server96 split digest " + code)
        verified[code] = dict(job=job, platform=entry["platform"], parent=entry["parent"],
                              split_sha256=ref["split_sha256"], config_sha256=ref["config_sha256"])
    require(git(PROJECT, "merge-base", branch.commit, BASE) == BASE, "server96 ancestry")
    changes = git(PROJECT, "diff", "--no-ext-diff", "--no-textconv", "--no-renames",
                  "--name-only", "-z", BASE, branch.commit).rstrip("\0").split("\0")
    visible = sorted(p for p in changes if p.startswith((ROOT, "daily/", "server96/")))
    return dict(platform="server96", commit=branch.commit, path=path+"verified.json", at=doc["at"],
                upstream=REV, base=BASE, modified_paths=len(changes), own_paths=visible,
                ignored_legacy_changes=sum(p.startswith(("reports/phase1/", "reports/dev2/")) for p in changes),
                dataset_sha256=digest_pairs(csvs), source_sha256=digest_pairs(objects),
                csv_paths=len(csvs), unique_csv=len(set(csvs.values())), files=len(objects),
                weights=len(weights), server_jobs=len(verified)-1, jobs=verified, split_rows=len(members),
                split_counts=dict(Counter(m["split"] for m in members)),
                state="输入已核验", eligible=False)

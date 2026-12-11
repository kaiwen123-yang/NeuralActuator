"""Check the pinned and later release, HF metadata and nine pre-existing video pairs."""
import argparse
import collections
import json
from pathlib import Path
import re
import subprocess

import cv2
import pandas as pd
from .appendix_f import SOURCE, require, sha256
from .audit import KIT, write_table

LATER = "541a93aac4368e73883e86a51f31a7add6bde059"
GH = "Frank-ZY-Dou/Dynamics-Modeling"
WEIGHTS_TAG = "neuralactuator-weights-v1.0"
PROJECT = "https://frank-zy-dou.github.io/projects/NeuralActuator/index.html"
NAD = "88838bce278e381a830a71af83e27dfbb1dac414"
MODELS = "cd58d48d465450ffb734ed8ba22e48266ccdb2f2"
PATTERN = re.compile(r"imitation|behavio[u]?r[ _-]?clon|visual.supervision|silhouette|"
                     r"SAM3|VGGT|L_BC|EasyHeC|expert.demo|\bBC.policy", re.I)
SUFFIX = (".py", ".yaml", ".sh", ".md", ".lock", ".txt")


def local(cache, url, fetch):
    if not cache.is_file() and fetch:
        cache.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-fsSL", "--retry", "2", url, "-o", str(cache)], check=True)
    require(cache.is_file(), f"missing metadata: {cache.name}, pass --fetch to retrieve")
    return cache


def check_code(r1, rec, cache, out, fetch):
    root = r1/"upstream"
    git = ["git", "-C", str(root)]
    tree = json.loads((rec/"release-tree.json").read_text())
    require(not tree["truncated"] and tree["sha"] == LATER, "unexpected later release")
    pinned = subprocess.check_output(git + ["ls-tree", "-r", SOURCE, "NeuralActuator"], text=True)
    original = {x.split("\t")[1]: x.split()[2] for x in pinned.splitlines()}
    later = {p["path"]:p["sha"] for p in tree["tree"]
             if p["type"] == "blob" and p["path"].startswith("NeuralActuator/")}
    require({p:h for p,h in original.items() if p.endswith(".csv")} ==
            {p:h for p,h in later.items() if p.endswith(".csv")}, "CSV tree changed")
    entries = []
    for ref, mapping in [(SOURCE, original), (LATER, later)]:
        for p, blob in sorted(mapping.items()):
            if not p.endswith(SUFFIX):
                continue
            if original.get(p) == blob:
                file = root/p
            elif p == "NeuralActuator/README.md":
                file = rec/"release-README.md"
            else:
                file = local(cache/p, f"https://raw.githubusercontent.com/{GH}/{ref}/{p}", fetch)
            actual = subprocess.check_output(["git", "hash-object", "--no-filters", str(file)], text=True).strip()
            require(blob == actual, f"source hash mismatch {p}")
            code = file.read_text(errors="replace")
            hits = sorted({m.group(0) for m in PATTERN.finditer(code)})
            entries.append({"revision": ref, "path": p, "git_blob": blob, "matches": "|".join(hits)})
    write_table(out/"source_scan.tsv", [dict(r, matches=r["matches"] or "NA") for r in entries])
    return {"pinned": SOURCE, "later": LATER, "pinned_files": len(original),
            "later_files": len(later), "text_files_scanned": dict(collections.Counter(
                i["revision"] for i in entries)), "query": PATTERN.pattern,
            "matching_files": [x for x in entries if x["matches"]],
            "identical_csv_count": sum(p.endswith(".csv") for p in later)}


def check_release(rec, cache, fetch):
    meta = {"releases.json": f"https://api.github.com/repos/{GH}/releases",
            "project.html": PROJECT,
            "NAD.json": "https://huggingface.co/api/datasets/frankzydou/NAD",
            "NeuralActuator.json": "https://huggingface.co/api/models/frankzydou/NeuralActuator"}
    for p, url in meta.items():
        local(cache/p, url, fetch)
    releases = json.loads((cache/"releases.json").read_text())
    release = next(r for r in releases if r["tag_name"] == WEIGHTS_TAG)
    original = {s.split()[0]:s.split()[2] for s in (rec/"published.tsv").read_text().splitlines()}
    assets = {a["name"]:a["digest"] for a in release["assets"]}
    require(assets == original, "GitHub release changed")
    nad = json.loads((cache/"NAD.json").read_text())
    models = json.loads((cache/"NeuralActuator.json").read_text())
    require(nad["sha"] == NAD and models["sha"] == MODELS, "HF snapshot changed")
    paths = [s["rfilename"] for s in nad["siblings"]]
    project = (cache/"project.html").read_text()
    return {"project_page": PROJECT, "page_sha256": sha256(cache/"project.html"),
            "code_links": re.findall(r'href="([^"]+)"[^>]*>Code</a>', project),
            "github_release": release["html_url"], "github_weights": assets,
            "hf_nad_sha": NAD, "hf_model_sha": MODELS,
            "hf_nad_formats": dict(collections.Counter(Path(p).suffix for p in paths)),
            "hf_nad_paths_with_100g": [p for p in paths if "100g" in p.lower()],
            "hf_checkpoints": [p["rfilename"] for p in models["siblings"]
                               if p["rfilename"].endswith(".pkl")]}


def check_camera(r1, rec, out):
    manifest = json.loads((KIT/"reports/phase1/video/camera_sources.json").read_text())
    assets = json.loads((rec/"nad-assets.json").read_text())
    require(manifest["revision"] == NAD == assets["sha"], "NAD metadata drift")
    listing = {s["rfilename"]: s for s in assets["siblings"]}
    cv2.setNumThreads(1)
    rows = []
    for row in manifest["sources"]:
        path = r1/"camera"/(row["task"]+".mp4")
        require(sha256(path) == row["sha256"] == listing[row["clip"]]["lfs"]["sha256"],
                "video digest mismatch")
        csv = r1/"upstream/NeuralActuator"/row["csv"]
        blob = subprocess.check_output(["git", "hash-object", "--no-filters", str(csv)], text=True).strip()
        require(blob == row["csv_git_blob"] == listing[row["csv"]]["blobId"], "wrong video pair")
        ts = pd.read_csv(csv, usecols=["timestamp"]).timestamp
        reader = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG,
                                  [cv2.CAP_PROP_N_THREADS, 1])
        require(reader.isOpened(), "video not readable")
        n, fps = int(reader.get(cv2.CAP_PROP_FRAME_COUNT)), reader.get(cv2.CAP_PROP_FPS)
        require(n == int(row["video"]["nb_frames"]) and fps == 24, "clip identity mismatch")
        for i in (0, n-1):
            reader.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = reader.read()
            require(ok and frame.shape[:2] == (1440, 1706), "frame decode failed")
        reader.release()
        duration = float(ts.iloc[-1]-ts.iloc[0])
        rows.append(dict(task=row["task"], clip=row["clip"], video_sha256=row["sha256"],
                         csv=row["csv"], csv_git_blob=blob, frames=n, fps=fps,
                         duration_s=n/fps, csv_rows=len(ts), csv_span_s=duration,
                         video_minus_csv_s=n/fps-duration, decoded_first_last=True,
                         author_frame_mapping="unresolved"))
    write_table(out/"camera.tsv", rows)
    delta = [r["video_minus_csv_s"] for r in rows]
    return {"clips_checked": len(rows), "video_minus_csv_range_s": [min(delta), max(delta)],
            "appendix_C_sequence_identified": False, "masks_verified": False,
            "joint_refinement_run": False, "soft_iou": None, "runtime_s": None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for p in ("r1", "records", "cache", "out"):
        parser.add_argument(p, type=Path)
    parser.add_argument("--fetch", action="store_true",
                        help="Retrieve missing public metadata and changed text files only")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    result = {"code": check_code(a.r1, a.records, a.cache, a.out, a.fetch),
              "release": check_release(a.records, a.cache, a.fetch),
              "visual": check_camera(a.r1, a.records, a.out)}
    (a.out/"materials.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["code"])
    print(result["visual"])

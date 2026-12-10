#!/bin/bash
# Prepare a NEW native installation using versioned project manifests. No system package installation.
set -euo pipefail
cd "$(dirname "$0")/.."
KIT=$PWD
B="${NA_RUNS_DIR:-$HOME/research/NA-runs}"
mkdir -p "$B"/{records,weights,logs,compat,tools,cache,inspection}
export NA_RUNS_DIR="$(realpath "$B")"; B="$NA_RUNS_DIR"
cd "$B"
if [[ ! -d source ]]; then
    git init -q source
    git -C source remote add origin https://github.com/Frank-ZY-Dou/Dynamics-Modeling.git
    git -C source remote set-url --push origin DISABLED
    rev=3926da3d8631fbe7d7f42ac6f6d116608a001d03
    git -C source fetch --depth=1 --filter=blob:none origin "$rev"
    git -C source sparse-checkout init --cone
    git -C source sparse-checkout set NeuralActuator
    git -C source -c core.autocrlf=false checkout --detach "$rev"
fi
test "$(git -C source rev-parse HEAD)" = 3926da3d8631fbe7d7f42ac6f6d116608a001d03
git -C source diff --exit-code HEAD -- NeuralActuator
if ! nvidia-smi -L >/dev/null; then
    test "$(cat /sys/module/nvidia/version)" = 580.178.04
    (cd compat
     while read -r sha file; do
         pkg="${file##*/}"; pkg="${pkg%%_*}"
         if [[ ! -s "$file" ]]; then apt-get download "$pkg=580.178.04-1ubuntu1"; fi
         echo "$sha  $file" | sha256sum -c -
         dpkg-deb -x "$file" extracted
     done < "$KIT/native/driver-packages.sha256")
fi
if [[ ! -x .na-py310/bin/python ]]; then python3.10 -m venv .na-py310; fi
source "$KIT/native/activate.sh"
python -c 'import sys,os,pathlib;assert sys.version_info[:2]==(3,10) and pathlib.Path(sys.prefix).resolve()==pathlib.Path(os.environ["NA_RUNS_DIR"])/".na-py310" and sys.prefix!=sys.base_prefix'
if [[ ! -e linux-kit ]]; then python "$KIT/native/make_kit.py"; fi
(cd linux-kit && bash run_wsl.sh check)
if [[ ! -x tools/uv/bin/uv ]]; then python -m pip install --target tools/uv 'uv==0.13.13'; fi
export UV_CACHE_DIR="$B/cache/uv" UV_LINK_MODE=hardlink UV_HTTP_TIMEOUT=160 UV_CONCURRENT_DOWNLOADS=5
tools/uv/bin/uv pip install --python "$B/.na-py310/bin/python" -r source/NeuralActuator/requirements.txt --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-first-match 'torch==2.14.1+cpu'
tools/uv/bin/uv pip install --python "$B/.na-py310/bin/python" --target tools/post --no-deps 'matplotlib==3.10.9' beautifulsoup4 soupsieve contourpy cycler kiwisolver pyparsing fonttools
python -m pip check
repo=Frank-ZY-Dou/Dynamics-Modeling
tag=neuralactuator-weights-v1.0
if [[ ! -s records/release-tree.json ]]; then
    gh api "repos/$repo/git/trees/541a93aac4368e73883e86a51f31a7add6bde059?recursive=1" > records/release-tree.json
fi
if [[ ! -s records/published.tsv ]]; then
    gh api "repos/$repo/releases/tags/$tag" --jq '.assets[]|[.name,.size,.digest]|@tsv' > records/published.tsv
fi
if [[ ! -s records/arxiv-v2.html ]]; then curl -fsSL --retry 4 https://arxiv.org/html/2607.11734v2 -o records/arxiv-v2.html; fi
while read -r sha file; do
    grep -Fq "sha256:$sha" records/published.tsv
    if [[ ! -s "weights/$file" ]]; then
        curl -fsSL --http1.1 --retry 4 --retry-all-errors "https://github.com/$repo/releases/download/$tag/$file" -o "weights/$file.part"
        echo "$sha  weights/$file.part" | sha256sum -c -
        mv "weights/$file.part" "weights/$file"
    fi
done < "$KIT/weights.sha256"
(cd weights && sha256sum -c "$KIT/weights.sha256")
if [[ ! -e inspection/upstream ]]; then ln -s "$B/source" inspection/upstream; fi
if [[ ! -e inspection/raw_audit ]]; then python -B "$KIT/audit_nad.py" source/NeuralActuator inspection/raw_audit --full; fi
python -B "$KIT/offline/inventory.py" inspection inspection/r0
python -B "$KIT/native/check_features.py" source/NeuralActuator inspection/r0

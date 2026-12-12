#!/usr/bin/env bash
# Local-only Jetson runtime. Arguments are the new directory, trusted Python base
# and a read-only installed JAX environment for this same Jetson.
set -euo pipefail
umask 077
dst="${1:?}"; runtime="${2:?}"; source_env="${3:?}"
[[ $(uname -m) = aarch64 && ! -e "$dst" && -d "$runtime" && -x "$source_env/bin/python" ]]
mkdir "$dst"
cd "$dst"
mkdir -p assets logs results cache tmp
cp -a "$runtime" ./python
./python/bin/python3.11 -I -B -m venv --without-pip ./venv
"$source_env/bin/python" -I -B - <<'PY'
import importlib.metadata as md, pathlib, sys, shutil, json, os
from packaging.requirements import Requirement
src=pathlib.Path(sys.prefix).resolve()/'lib/python3.11/site-packages'
dst=pathlib.Path('venv/lib/python3.11/site-packages').resolve()
required={'jax','jaxlib','jax-cuda12-plugin','jax-cuda12-pjrt','flax','numpy','scipy','pyyaml','packaging'}
seen={}
while required:
    name=required.pop()
    pkg=md.distribution(name)
    key=pkg.metadata['Name'].lower().replace('_','-')
    if key in seen:continue
    assert pathlib.Path(pkg.locate_file('')).resolve()==src, key
    seen[key]=pkg.version
    for raw in pkg.requires or ():
        spec=Requirement(raw)
        if spec.marker is None or spec.marker.evaluate({'extra':''}): required.add(spec.name)
    for item in pkg.files:
        if '..' in item.parts or item.is_absolute() or item.suffix in {'.pyc','.pth'} or '__pycache__' in item.parts:continue
        f=src/item
        if not f.is_file():continue
        assert f.resolve().is_relative_to(src)
        dest=dst/item
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
print('isolated distributions',len(seen),seen)
pathlib.Path('results/packages.json').write_text(json.dumps(seen,sort_keys=True,indent=2)+'\n')
PY
env -u PYTHONHOME -u PYTHONPATH HOME="$dst" JAX_PLATFORMS=cuda JAX_PLATFORM_NAME=gpu XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 XDG_CACHE_HOME="$dst/cache" PATH="/usr/local/cuda/bin:$PATH" ./venv/bin/python -I -B - <<'PY'
import sys,pathlib,jax,flax,numpy
print('prefix',sys.prefix,sys.base_prefix)
for mod in [jax,flax,numpy]:assert pathlib.Path(mod.__file__).resolve().is_relative_to(pathlib.Path.cwd()/'venv')
print(jax.devices(),flax.__version__)
assert jax.default_backend()=='gpu'
print(jax.numpy.ones(3).block_until_ready())
PY

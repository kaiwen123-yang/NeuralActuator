#!/usr/bin/env bash
# Installed next to bundle01 on Orin. No network or device access beyond CUDA.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
digest=0fc80a0fb7e3c3e76dee716532f67a00ee519a957e2d818329d63a0790333d89
[[ "$(uname -m)" = aarch64 && -f ./venv/bin/python ]]
echo "$digest  bundle01/manifest.json" | sha256sum -c -
case "${1:-verify}" in
  verify)
    ./venv/bin/python -I -B - <<'PY'
import pathlib,hashlib,json,sys
root=pathlib.Path.cwd()
assert root in pathlib.Path(sys.prefix).parents and root in pathlib.Path(sys.base_prefix).parents
m=json.loads((root/'bundle01/manifest.json').read_text())
for name,h in m['files'].items():
    p=root/'bundle01'/name
    assert p.resolve().parent==root/'bundle01' and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==h
print(len(m['files']),'files checked')
PY
    ;;
  default|check-fp32)
    folder=$(mktemp -d "$PWD/results/replay.XXXXXXXX")
    echo "Output $folder"
    bash ./run_nx.sh bundle01 "$digest" "$folder/measured" "$1" >"$folder/console.log" 2>&1
    cat "$folder/measured/public/summary.json"
    ;;
  *) exit 2 ;;
esac

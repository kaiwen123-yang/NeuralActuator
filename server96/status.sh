#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/activate.sh"
cd "$NA_ROOT"
date -Is
tmux list-sessions 2>/dev/null | grep '^na96-' || true
nvidia-smi --query-gpu=name,memory.used,memory.free,utilization.gpu --format=csv
df -h .
if [[ -f reports/status.tsv ]]; then cut -f1-5,7-10 reports/status.tsv; fi
python - <<'PY'
from pathlib import Path
import json
for f in sorted(Path('state').glob('*.diagnostic.json')):
 d=json.loads(f.read_text())
 print(d['job'],d['status'],[(r['window'],r['card_mib'],r['process_mib']) for r in d['windows']])
for f in sorted(Path('state/jobs').glob('*.json')):
 d=json.loads(f.read_text())
 if d['status'] in ('preparing','training','evaluating','failed'):
  print(d['code'],d['status'],d['run_id'])
  if d.get('run_id'):
   log=Path('runs')/d['run_id']/'console.log'
   if log.exists():
    with log.open('rb') as stream:
     stream.seek(max(0,log.stat().st_size-680))
     print(stream.read().decode(errors='replace').replace('\r','\n'))
PY

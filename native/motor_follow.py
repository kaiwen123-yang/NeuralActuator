"""Listen to one independent R2-M chain only. Never enter remaining.stages."""
from follow import R, journal, current, receipt, scope_plot
from pathlib import Path
import sys
q=Path(sys.argv[1]).resolve()
assert q.parent==R and q.name.startswith('motor-queue-') and (q/'order.txt').read_text().strip()=='motor'
current();scope_plot()
journal.issue=receipt
journal.watch(q,int(sys.argv[2]))
print('R2-M observer finished. No other job or phase dispatched.',flush=True)

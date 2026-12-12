"""Record only the authorized R2-F queue. No successor, restart or scheduled action."""
from pathlib import Path
import sys
from follow import R, current, journal, receipt, scope_plot

q=Path(sys.argv[1]).resolve()
assert q.parent==R and q.name.startswith('free-queue-') and (q/'order.txt').read_text().split()==['free']
current()
scope_plot()

def local_note(base,tag,body,folder=None):
    # Keep queue-level messages distinct from the earlier manual motor exit.
    if tag=='R2-queue-halt':
        tag='R2-F-queue-halt'
    if tag=='R2-free':
        body=body.replace('继续按依赖执行剩余训练与独立对照，最终逐表比较时保留该限制。',
                          '本次仅执行空载链，未启动其他链、独立修正或实机实验。')
    receipt(base,tag,body,folder)

journal.issue=local_note
journal.watch(q,int(sys.argv[2]))
print('R2-F observer finished. No other job or phase dispatched.',flush=True)

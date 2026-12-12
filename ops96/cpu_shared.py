"""D54 CPU companions. No model imports, ticket creation, launching or signalling."""
from common import *
import fcntl
from signals96 import Changes,MOVED,CLOSE
from relay_policy import require

OUT=PUBLIC/'parallel/cpu-20261212'
AREA=ROOT/'backfill-mjx310'
BASE='889d6cda102bd1a5a8952eaeb1767e9be5e3ce0f'
SUP='2e96da14a0a13b341d3335f09a8da46c28c55907'
FREEZE='5cefb8c34719e9632b069933d935b56cda789c7c35d3d37aef7ea45e951c08f9'
END=STATE/'backfill310.finished'
CREATE=0x100
def setup():
    require(not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and
            os.environ['JAX_PLATFORMS']=='cpu' and os.environ['JAX_PLATFORM_NAME']=='cpu','cpu isolation')
    require(sha(PUBLIC/'r0/jobs.json')==read(STATE/'gate.json')['jobs'],'original inventory')
    require(not git(KIT,'status','--porcelain') and git(SRC,'rev-parse','HEAD')==REV,'commit')
    require(Path(__file__).resolve().parents[1]==KIT,'mixed tooling')
    return git(KIT,'rev-parse','HEAD')

def exclusive(kind):
    OUT.mkdir(exist_ok=True,parents=True)
    f=(ROOT/'tmp'/('cpu-worker-'+kind+'.lock')).open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f

def events(ch):
    batch=list(ch.take())
    require(all(wd>=0 for wd,_,_ in batch),'inotify overflow')
    return batch

def same_file_state(a,b):
    fields=('st_dev','st_ino','st_size','st_mode','st_ctime_ns','st_mtime_ns','st_uid','st_nlink')
    return all(getattr(a,k)==getattr(b,k) for k in fields)

"""Keep the legacy execution ID visible to all six owners. Select the new queue separately."""
from common import *
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server96'))

def main(mode):
    if mode=='worker':
        from w1_lanes import worker
        return worker(sys.argv[2],int(sys.argv[3]))
    if mode=='activate':
        from w1_activate import run
    elif mode=='check':
        from w1_checks import run
    elif mode=='guard':
        from exit_watch import run
    else:raise ValueError(mode)
    return run()

if __name__=='__main__':sys.exit(main(sys.argv[1]))

"""Read verified fixed-jaw PiPER H histories on CPU with NumPy; no control API."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np


def episodes(root,split,view='command'):
    """Yield (manifest row, numeric arrays) for one split, one view, one recording at a time."""
    root=Path(root).resolve()
    if split not in ('train','validation','test') or view not in ('command','nad17'):
        raise ValueError("unknown split or view")
    manifest=root/'manifest.jsonl'
    for row in map(json.loads,manifest.read_text(encoding='utf8').splitlines()):
        if row['split']!=split:
            continue
        path=(root/row['relative_root']/(view+'.npz')).resolve()
        if path.parent.parent != root/split or path.parent.name!=row['id']:
            raise ValueError("manifest traversal or mixed split")
        key='command_sha256' if view=='command' else 'grid_sha256'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row[key]:
            raise ValueError('hash mismatch '+row['id'])
        with np.load(path,allow_pickle=False) as z:
            arrays={k:z[k] for k in z.files}
        yield row,arrays


def samples(root,split='train',view='command'):
    """Nine past/current observations and one next-state target, with t and t+1 in ns."""
    for row,x in episodes(root,split,view):
        ix=x['history9_next']
        if ix.ndim!=2 or ix.shape[1]!=10 or not x['valid'][ix].all():
            raise ValueError('damaged windows')
        for win in ix:
            past,future=win[:9],win[9]
            q=x['q_rad'][past]
            if view=='command':
                goal=x['goal_rad'][past]
                width_goal=x['goal_width_m'][past]
            else:
                ids=x['arm_source_row'][past]
                if (ids<0).any():
                    raise ValueError('missing goal')
                goal=x['goal_table_rad'][ids]
                width_goal=x['grip_goal_table_m'][x['grip_source_row'][past]]
            yield dict(episode=row['id'],time_ns=x['t_ns'][past],next_time_ns=x['t_ns'][future],
                       q_rad=q,goal_rad=goal,error_rad=goal-q,
                       width_m=x['grip_width_m' if view=='nad17' else 'width_m'][past].reshape(-1,1),
                       goal_width_m=width_goal,motor_rad_s=x['motor_rad_s'][past],
                       current_A_sdk=x['current_i16'][past]*1.e-3,
                       voltage_V=x['voltage_V'][past],motor_C=x['motor_C'][past],
                       q_next_rad=x['q_rad'][future],
                       width_next_m=float(x['grip_width_m'][future] if view=='nad17' else x['width_m'][future,0]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    parser.add_argument('--split',choices=['train','validation','test'],default='train')
    parser.add_argument('--view',choices=['command','nad17'],default='command')
    a=parser.parse_args()
    count=0
    for sample in samples(a.root,a.split,a.view):
        if count==0:
            print({k:np.shape(v) for k,v in sample.items()})
        count+=1
    print(a.split,a.view,count)

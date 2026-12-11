"""Check the first published D54 R1 snapshot without logging into the training server."""
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from compare_runs import R1, OUT, read, j, digest, save, tab
REV='420845f3234b58c5c3e0deb7f6d9e1e5a6cd3b37'


def main(work):
    d=work/('s-'+REV[:7])/'reports/server96/r1'
    dev=work/'reports/dev2/r1'
    base=OUT/'comparison'
    summary={}
    cells=[]
    def index(path):
        return {(r['group'],r['task'],r['window']):r for r in read(path/'tasks.tsv')}
    a,b=index(R1),index(dev)
    source={(x['group'],x['task']):(x['n'],x['source']) for x in read(R1/'artifacts.tsv')}
    models={r['config']:r for r in read(OUT/'architecture/models.tsv') if r['checkpoint']!='omx_weight_all.pkl'}
    videos=[]
    (work/'frames').mkdir(exist_ok=True)
    for group in ('weight_all','force_sensor'):
        folder=d/group
        info=j(folder/'result.json')
        assert info['stage']=='R1' and info['evaluation_exit_code']==0
        assert info['eval_config_sha256']==models[group]['config_sha256']
        assert info['checkpoint_sha256']==models[group]['sha256']
        ids=read(folder/'artifacts.tsv')
        for r in ids:
            assert (r['n'],r['source'])==source[group,r['task']]
        rows=index(folder)
        assert set(rows)=={k for k in a if k[0]==group}=={k for k in b if k[0]==group}
        for key,z in rows.items():
            assert z['n']==a[key]['n']==b[key]['n']
            for k in ('J1_deg','J2_deg','J3_deg','J4_deg','finger_mm','xyz_N','Fx_N','Fy_N','Fz_N'):
                x,y,v=map(float,[a[key][k],b[key][k],z[k]])
                assert np.isfinite([x,y,v]).all()
                cells.append(dict(group=group,task=key[1],window=key[2],n=z['n'],metric=k,personal=x,
                     dev2=y,server=v,server_minus_personal=v-x,server_minus_dev2=v-y,dev2_minus_personal=y-x))
        focus=[x for x in cells if x['group']==group and x['metric']=='xyz_N']
        summary[group]=dict(tasks=len(ids),steps=sum(int(x['n']) for x in ids),windows=len(rows),
                     max_abs_xyz_vs_pc=max(abs(x['server_minus_personal']) for x in focus),
                     max_abs_xyz_vs_dev2=max(abs(x['server_minus_dev2']) for x in focus))
        for p in folder.glob('*.mp4'):
            cap=cv2.VideoCapture(str(p))
            n=0
            while True:
                ok,img=cap.read()
                if not ok:break
                if n==100:cv2.imwrite(str(work/'frames'/('server_'+p.stem+'.jpg')),img)
                n+=1
            assert n==int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) and n>100
            cap.release()
            videos.append(dict(path=p.name,frames=n,sha256=digest(p)))
        for f in (folder/'curves').glob('*.png'):
            with Image.open(f) as im: im.verify()
    assert len(cells)==99*9
    tab(base/'three_hosts.tsv',cells)
    save(base/'three_hosts.json',dict(commit=REV,summary=summary,videos=videos,cells=len(cells)))
    print(summary)


if __name__=='__main__':main(Path(sys.argv[1]).resolve())

"""Check local-only media integrity, time alignment, prediction hashes and concatenation."""
from pathlib import Path
import subprocess
import hashlib
import numpy as np
from recordings import require,sha,dump
from movies import OUTPUT,FFMPEG,FFENV,FPS,probe,NAMES,arrays,TASKS
from report import REPORT, RUN, OLD, read, archived

def replay(path):
    # All frames decoded, reduced to a comparison raster in memory; no extracted video on disk.
    text=subprocess.check_output([FFMPEG,'-nostdin','-v','error','-xerror','-threads','2','-i',str(path),
       '-vf','scale=480:270:flags=area','-pix_fmt','yuv420p','-vsync','0','-f','framemd5','-'],
       env=FFENV,text=True)
    return [s.split(',')[-1].strip() for s in text.splitlines() if s and not s.startswith('#')]

def check():
    info=read(OUTPUT/'videos.json')
    require(info==read(REPORT/'videos.json'),'receipt mismatch')
    combined=OUTPUT/info['file']
    require(sha(combined)==info['sha256'],'combined hash')
    frames=[];audit=[]
    for k,v in zip(NAMES,info['clips'],strict=True):
        g=TASKS[k][0]
        require(k==v['trial'] and g==v['group'],'clip order')
        require(v['A_updates']==501 and v['B_updates']==500,'not final states')
        start_frame=len(frames)
        path=OUTPUT/v['file']
        require(sha(path)==v['sha256'] and probe(path,v['frames'])==v['probe'],'clip changed')
        a=OLD/g/'at_000500.npz'
        b=RUN/g/'at_000500.npz'
        require(sha(a)==v['A_prediction'] and sha(b)==v['B_prediction'],'source digest')
        scores=archived(g,500)
        for method in ('A','B'):
            row=scores[method]['tasks'][k]
            expect=[np.mean(row['mae'][:6]),row['mae'][6]]
            require(np.allclose(v[method+'_arm_and_finger'],expect,atol=1e-8,rtol=1e-8),'score overlay')
        tr,y,start,_,clock=arrays(b,k)
        samples=tr['t']
        master=samples[0]+np.rint(np.arange(v['frames'])*1.e9/FPS).astype('int64')
        cam=np.searchsorted(clock,master,side='right')-1
        age=master-clock[np.maximum(cam,0)]
        valid=(cam>=0)&(age<=150000000)
        require(np.all(age[valid]>=0) and v['missing_camera']==int((~valid).sum()),'clock alignment')
        stamps=replay(path)
        require(len(stamps)==v['frames'],'lost frames')
        frames.extend(stamps)
        audit.append(dict(trial=k,start_frame=start_frame,chapter_seconds=start_frame/FPS,
            frames=len(stamps),unmatched_camera=int((~valid).sum()),paired_predictions=True,
            source_segments=int(start.sum()),age_p95_ms=float(np.percentile(age[valid],95)*1e-6)))
    joined=replay(combined)
    require(frames==joined,'combined frames differ from the separate films')
    report=dict(frames=len(frames),duration_s=len(frames)/FPS,clips=audit,
                concatenation_at_480x270_equal=True,frame_order_signature=hashlib.sha256(''.join(joined).encode()).hexdigest())
    dump(REPORT/'media_check.json',report)
    print(report)

if __name__=='__main__':check()

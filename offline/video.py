"""Silent, timestamp-sampled side-by-side OMX replays. No camera images or new simulations."""
import os, sys, json, subprocess, math, hashlib
from pathlib import Path
from functools import lru_cache
os.environ.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont
import yaml, mujoco
from inventory import save
W,H,FPS=1280,720,20
PAN=424
FONT=Path(os.environ.get('NA_FONT','/mnt/c/Windows/Fonts/msyh.ttc'))
@lru_cache(None)
def font(size):return ImageFont.truetype(str(FONT),size)
A='#087570';B='#cb530c';INK='#132938';S='#4e6471';BG='#f7f9fb'
def txt(d,x,y,s,size=20,c=INK,anchor='lm'):
    d.text((x,y),s,fill=c,font=font(size),anchor=anchor)
def video(root,out,preview=False):
    os.chdir(root)
    sys.path.insert(0,str(root))
    import render_rollout as rr
    out.mkdir(parents=True,exist_ok=True)
    names={'free':[('no_load_no_gripper','backward_forward','空载往返',None)],
           'hold':[('weight_all','go_up_stay_400g','400 g 举持',2)],
           'pick':[('weight_all','pick_place_500g','500 g 抓放',2)],
           'directions':[('force_sensor',f'force_{a}_{sign}',f'六方向外力    {op}{a.upper()}',i)
             for i,a in enumerate('xyz') for sign,op in (('plus','+'),('minus','−'))]}
    m=rr.build_omx_scene('0.84 0.90 0.93',640,PAN)
    m.vis.quality.offsamples=2
    d=mujoco.MjData(m)
    renderer=mujoco.Renderer(m,height=PAN,width=640)
    cam=mujoco.MjvCamera()
    cam.azimuth=107;cam.elevation=-17;cam.distance=.94
    cam.lookat[:]=[.182,0,.152]
    anchor=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'end_effector_target')
    def arm(q,f,real):
        m.geom_rgba[m.geom_type==mujoco.mjtGeom.mjGEOM_MESH,:3]=[.26,.84,.78] if real else [1,.66,.33]
        rr.set_arm_qpos('omx',m,d,q)
        mujoco.mj_forward(m,d)
        renderer.update_scene(d,camera=cam)
        if f is not None: rr.add_force_arrow(renderer.scene,d.xpos[anchor].copy(),f,.019,rr.ARROW_RGBA)
        return Image.fromarray(renderer.render())
    manifest={}
    try:
        for name,jobs in names.items():
            dest=out/(name+'.mp4')
            segments=[];count=0
            if not preview:
                proc=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                    '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','4','-preset','fast','-crf','19',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
            try:
                for jobno,(group,task,title,axis) in enumerate(jobs):
                    print(name,task,flush=True)
                    cam.distance={'free':.61,'hold':.56,'pick':.56,'directions':.52}[name]
                    cam.lookat[:]=[{'free':.14,'hold':.145,'pick':.10,'directions':.112}[name],0,.127]
                    cam.azimuth=126 if 'force_y' in task else 106
                    npz=root/'outputs'/f'{group}_rollouts'/f'{task}_rollout.npz'
                    robot,pred,ref,fp,fr=rr.load_rollout(str(npz))
                    assert robot=='omx' and len(ref)==len(pred)
                    cfg=yaml.safe_load((root/'configs'/f'{group}.yaml').read_text())
                    df=pd.read_csv(root/cfg['test_datasets'][task])
                    t=df.timestamp.to_numpy()[:-1]; t=t-t[0]
                    assert len(t)==len(pred) and np.all(np.diff(t)>0)
                    if axis is None:
                        j=int(np.ptp(ref[:,:4],axis=0).argmax())
                        a=np.rad2deg(ref[:,j]);b=np.rad2deg(pred[:,j]);lab=f'J{j+1}  /  °'
                        refname='记录角度'
                    else:
                        a=fr[:,axis];b=fp[:,axis];lab='F'+'xyz'[axis]+'  /  N'
                        refname='传感器实测' if group=='force_sensor' else '名义载荷标签'
                    low=min(0,float(min(a.min(),b.min())));high=max(0,float(max(a.max(),b.max())))
                    pad=max(.025,(high-low)*.09)
                    low-=pad; high+=pad
                    x=180+np.rint(1058*t/t[-1]).astype(int)
                    def yy(v):return 669-(v-low)/(high-low)*103
                    header=Image.new('RGB',(W,H),BG);g=ImageDraw.Draw(header)
                    g.rectangle((0,0,W,5),fill=A)
                    txt(g,28,34,'OMX    /    '+title,26)
                    txt(g,1250,34,'NeuralActuator    ·    R1    /    MJX',19,S,'rm')
                    txt(g,28,76,'真实记录轨迹回放',22,A)
                    txt(g,668,76,'物理仿真预测轨迹',22,B)
                    txt(g,28,554,lab,22)
                    txt(g,28,599,refname,18,A)
                    txt(g,28,639,'模型预测',18,B)
                    for v in np.linspace(low,high,3):
                        y=yy(v);g.line((180,y,1238,y),fill='#d2dde4',width=1)
                        txt(g,171,y,f'{v:.1f}',15,S,'rm')
                    for sec in np.linspace(0,t[-1],6):
                        xx=180+1058*sec/t[-1]
                        txt(g,xx,693,f'{sec:.1f} s',15,S,'mm')
                    for v,col in [(a,A),(b,B)]:
                        pts=list(zip(x.tolist(),yy(v).tolist()))
                        if col==A:g.line(pts,fill=col,width=4)
                        else:
                            for k in range(1,len(pts)):
                                if (x[k]//9)%2==0:g.line(pts[k-1:k+1],fill=col,width=3)
                    sec=np.arange(0,t[-1]+cfg['data_dt'],1/FPS)
                    ids=np.abs(t[:,None]-sec[None,:]).argmin(axis=0)
                    segments.append(dict(task=task,start_frame=count,frames=len(ids),source_steps=len(t),span_s=float(t[-1]),
                                     input_sha256=hashlib.sha256(npz.read_bytes()).hexdigest()))
                    for idx in ([int(ids[len(ids)//2])] if preview else ids):
                        im=header.copy();g=ImageDraw.Draw(im)
                        im.paste(arm(ref[idx],fr[idx] if axis is not None else None,True),(0,100))
                        im.paste(arm(pred[idx],fp[idx] if axis is not None else None,False),(640,100))
                        g.line((639,100,639,523),fill=BG,width=3)
                        txt(g,606,76,f'{a[idx]:+.2f}  '+('N' if axis is not None else '°'),21,A,'rm')
                        txt(g,1248,76,f'{b[idx]:+.2f}  '+('N' if axis is not None else '°'),21,B,'rm')
                        txt(g,1240,547,f'{jobno+1} / {len(jobs)}     '+f'{t[idx]:05.2f} s     ·     {idx+1} / {len(t)}',16,S,'rm')
                        txt(g,180,547,'双侧为同一视角的模型回放    ·    位置取下一帧，力取当前帧' if axis is not None else '双侧为同一视角的模型回放    ·    空载模型仅评估位置',16,S)
                        g.line((x[idx],565,x[idx],669),fill=INK,width=2)
                        for v,col in [(a,A),(b,B)]:
                            y=yy(v[idx]);g.ellipse((x[idx]-5,y-5,x[idx]+5,y+5),fill=col,outline='white')
                        if preview:im.save(out/(task+'.png'))
                        else:proc.stdin.write(im.tobytes())
                        count+=1
            finally:
                if not preview:
                    proc.stdin.close()
                    if proc.wait():raise RuntimeError(name)
            if not preview:
                manifest[name]=dict(frames=count,segments=segments)
                save(out/'segments.json',manifest)
    finally:
        renderer.close()

def verify(out):
    result={}
    seg=json.loads((out/'segments.json').read_text())
    assert len(seg)==4 and len(seg['directions']['segments'])==6
    for video,job in seg.items():
        file=out/(video+'.mp4')
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries',
          'stream=codec_name,width,height,pix_fmt,nb_read_frames,avg_frame_rate,duration','-of','json',str(file)]))['streams']
        assert len(info)==1 and info[0]['codec_name']=='h264' and int(info[0]['nb_read_frames'])==job['frames']
        assert (info[0]['width'],info[0]['height'],info[0]['pix_fmt'])==(W,H,'yuv420p')
        subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(file),'-f','null','-'],check=True)
        result[video]={**info[0],'bytes':file.stat().st_size,'full_decode':'pass','sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
    save(out/'playback.json',result)
    print(result)
if __name__=='__main__':
    root,out=[Path(s).resolve() for s in sys.argv[1:3]]
    if 'verify' not in sys.argv:video(root,out,'preview' in sys.argv)
    if 'preview' not in sys.argv:verify(out)

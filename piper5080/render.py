"""Offline synchronized v2 video, using wrist timestamps rather than the MP4 frame rate."""
import os,sys,json,csv,time,subprocess,argparse
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import mujoco as mj
from recordings import DS,HERE,ROOT,require,sha,dump,load_episode
from plant import make,pack

TASKS={'circle_cw_05':('fixed','固定夹爪','顺时针圆周'),
       'extend_03':('fixed','固定夹爪','整臂前伸与后收'),
       'pick_empty_08':('moving','活动夹爪','空中模拟抓放'),
       'jaw_03':('moving','活动夹爪','独立开合')}
TOOLS=Path(os.environ['NR'])/'tools/local/usr'
FFENV=dict(os.environ,LD_LIBRARY_PATH=str(TOOLS/'lib/x86_64-linux-gnu'))
FPS=15
OUT=ROOT.parent/'deliverables02'
W,H=1600,960
DARK='#122838';SUB='#506577';BG='#edf2f5';TEAL='#007f83';ORANGE='#ce541b';BORDER='#d1dce3'
FONT=Path(os.environ.get('FONT_DIR','/mnt/c/Windows/Fonts'))
@lru_cache(maxsize=50)
def font(n,bold=False):
    return ImageFont.truetype(str(FONT/('msyhbd.ttc' if bold else 'msyh.ttc')),n)
def label(d,x,y,txt,n=20,c=DARK,b=False,anchor='lm'):
    d.text((x,y),str(txt),font=font(n,b),fill=c,anchor=anchor)
def rect(d,xy,color='white',r=14):
    d.rounded_rectangle(xy,r,fill=color)

def axis_chart(d,x,y,w,h,name,unit,real,pred,t,bounds,starts):
    rect(d,(x,y,x+w,y+h))
    label(d,x+15,y+23,name,20,b=True)
    label(d,x+w-14,y+23,unit,17,SUB,anchor='rm')
    good=np.r_[real[np.isfinite(real)],pred[np.isfinite(pred)]]
    lo,hi=np.min(good),np.max(good)
    rg=max(hi-lo,6. if unit=='°' else 3.)
    middle=(lo+hi)/2.
    lo,hi=middle-rg*.60,middle+rg*.60
    left,right,top,bottom=x+61,x+w-17,y+50,y+h-18
    xx=left+(t-bounds[0])/(bounds[1]-bounds[0])*(right-left)
    for val in (hi,middle,lo):
        yy=top+(hi-val)/(hi-lo)*(bottom-top)
        d.line((left,yy,right,yy),fill='#e1e9ee',width=1)
        label(d,left-6,yy,('%d'%round(val)) if rg>30 else ('%.1f'%val),14,SUB,anchor='rm')
    for xx1 in xx[starts]:
        d.line((xx1,top,xx1,bottom),fill='#dbe1e5',width=1)
    for is_pred,a,color in [(True,pred,ORANGE),(False,real,TEAL)]:
        py=top+(hi-a)/(hi-lo)*(bottom-top)
        pts=[]
        for j,(fx,fy) in enumerate(zip(xx,py)):
            if not np.isfinite(fy) or (is_pred and starts[j]):
                if len(pts)>1:d.line(pts,fill=color,width=3,joint='curve')
                pts=[]
            if np.isfinite(fy):pts.append((int(fx),int(fy)))
        if len(pts)>1:d.line(pts,fill=color,width=3,joint='curve')
    return left,right,top,bottom,lo,hi

def arrays(path,key):
    m=next(z for z in map(json.loads,(DS/'manifest.jsonl').read_text().splitlines()) if z['id']==key)
    require(m['split']=='test','wrong split')
    tr=load_episode(m)
    with np.load(path,allow_pickle=False) as z:
        pred=z[key+'_q'];starts=z[key+'_start'];tau=z[key+'_u']
    valid=np.zeros(len(pred),bool)
    for a,b in tr['segs']:
        if b-a<2:continue
        require(starts[a] and np.allclose(pred[a],tr['state'][a]),'missing true start')
        valid[a:b]=True
    require(np.array_equal(np.isfinite(pred).all(1),valid),'invalid coverage')
    with np.load(DS/m['relative_root']/'wrist_clock.npz',allow_pickle=False) as z:
        c=z['obs_ns']
    with (ROOT.parent/'private/rgb'/key/'wrist.csv').open() as f:
        raw=np.array([(int(r['image_index']),int(r['obs_ns'])) for r in csv.DictReader(f)])
    require(np.array_equal(raw[:,0],np.arange(len(c))) and np.array_equal(c,raw[:,1]),'camera timing')
    return tr,pred,starts,tau,c

class Scene:
    def __init__(self):
        self.m=make(True)
        self.m.geom_size[0,:2]=[15.,15.]
        self.m.vis.map.zfar=120.
        self.m.vis.quality.shadowsize=1024
        self.d=mj.MjData(self.m)
        self.renderer=mj.Renderer(self.m,height=382,width=504)
        self.cam=mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.azimuth=119;self.cam.elevation=-27;self.cam.lookat[:]=[.065,0,.232];self.cam.distance=1.11
    def fit(self,values):
        # Identical fixed camera for both columns. Make the plane translucent
        # when an unconverged simulated pose passes below it. Never clip joint values.
        az,el=np.radians([self.cam.azimuth,self.cam.elevation])
        f=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
        right=np.array([np.sin(az),-np.cos(az),0.])
        axes=np.stack([right,np.cross(right,f),f])
        box=self.m.geom_aabb[-11:]
        needed=1.11
        depth=0.
        for pose in values:
            if not np.isfinite(pose).all():continue
            self.d.qpos[:]=pack(pose)
            mj.mj_forward(self.m,self.d)
            rotation=self.d.geom_xmat[-11:].reshape(-1,3,3)
            xyz=self.d.geom_xpos[-11:]+(rotation@box[:,:3,None])[:,:,0]
            screen=(xyz-self.cam.lookat)@axes.T
            size=(np.abs(axes@rotation)@box[:,3:,None])[:,:,0]
            proj=(np.abs(screen[:,:2])+size[:,:2])/[504/382,1.]
            needed=max(needed,float(np.max(proj.max(axis=1)/(.94*np.tan(np.radians(self.m.vis.global_.fovy/2)))-screen[:,2]+size[:,2])))
            depth=min(depth,float((xyz[:,2]-(np.abs(rotation[:,2,:])*box[:,3:]).sum(1)).min()))
        self.cam.distance=needed
        self.through=depth<-.005
        if self.through:
            self.m.geom_rgba[0,3]=.25
            self.m.geom_rgba[1:-11,3]=.12
    def draw(self,y):
        self.d.qpos[:]=pack(y)
        mj.mj_forward(self.m,self.d)
        self.renderer.update_scene(self.d,camera=self.cam)
        return Image.fromarray(self.renderer.render())
    def close(self):self.renderer.close()

def video(run,key,tag,ep,preview=False):
    name,track,task=TASKS[key]
    run=Path(run)
    src=run/name/(tag+'.npz')
    tr,pred,starts,tau,clock=arrays(src,key)
    # One uniform real-time video clock; last preceding measurement in both streams.
    ts=tr['t'];t=(ts-ts[0])*1e-9
    T=np.arange(int(t[-1]*FPS)+1)/FPS
    master=ts[0]+np.rint(T*1e9).astype(np.int64)
    js=np.searchsorted(ts,master,'right')-1
    ii=np.searchsorted(clock,master,'right')-1
    ages=master-clock[np.maximum(ii,0)]
    usable=(ii>=0)&(ages<=150_000_000)
    scene=Scene()
    scene.fit(np.concatenate([tr['state'][js],pred[js]]))
    OUT.mkdir(exist_ok=True)
    dst=OUT/f'{key}_{tag}_e{ep:06d}.mp4'
    stage=dst.with_name(dst.stem+'.writing.mp4')
    require(not dst.exists() or preview,'preserve existing output')
    sensor=ROOT.parent/'private/rgb'/key/'wrist.mp4'
    rd=subprocess.Popen([str(TOOLS/'bin/ffmpeg'),'-nostdin','-v','error','-threads','1','-i',str(sensor),
                         '-vf','crop=432:240:104:240,scale=504:280','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],
                         stdout=subprocess.PIPE,env=FFENV)
    if not preview:
        wr=subprocess.Popen([str(TOOLS/'bin/ffmpeg'),'-nostdin','-v','error','-y',
              '-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','pipe:0',
              '-an','-c:v','libx264','-crf','17','-threads','3','-preset','veryfast','-pix_fmt','yuv420p',
              '-movflags','+faststart',str(stage)],stdin=subprocess.PIPE,env=FFENV)
    base=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(base)
    d.rectangle((0,0,W,87),fill=DARK)
    label(d,30,30,'NeuralActuator   /   PiPER H',29,'white',True)
    label(d,30,65,f'{track}    ·    {task}    /    {key}    ·    测试轨迹',18,'#c3d9e1')
    label(d,1198,31,f'训练快照   {ep:,} 轮',23,'#ffcd97',True,anchor='rm')
    label(d,1198,62,'原始参数  RAW    /    空载分段滚动',17,'#c3d9e1',anchor='rm')
    for x,title,c in [(28,'01    实机腕部相机  ·  局部画面',DARK),(548,'02    实测关节角驱动的模型',TEAL),(1068,'03    神经执行器预测  ·  MJX',ORANGE)]:
        rect(d,(x,105,x+504,541))
        label(d,x+15,132,title,21,c,True)
    label(d,44,465,'六轴平均绝对偏差',17,SUB)
    label(d,304,465,'单指绝对偏差',17,SUB)
    label(d,32,572,'关节与夹爪反馈',23,DARK,True)
    for x,title,color in [(375,'实测',TEAL),(522,'滚动预测',ORANGE)]:
        d.line((x,572,x+42,572),fill=color,width=4)
        label(d,x+52,572,title,18,color)
    label(d,1568,572,'灰线为分段起点  ·  缺失处不插值  ·  以实录电流和目标为条件',17,SUB,anchor='rm')
    v=np.r_[np.repeat(180/np.pi,6),2000.]
    real=tr['state']*v;sim=pred*v
    delta=np.abs(real-sim);delta[starts]=np.nan
    limits=[]
    for k in range(8):
        x=28+(k%4)*390;y=599+(k//4)*166
        if k<7:
            a,b=real[:,k],sim[:,k]
            title='J'+str(k+1) if k<6 else '夹爪总开度'
        else:a,b=np.full(len(t),np.nan),delta[:,:6].mean(1);title='六轴平均绝对偏差'
        limits.append(axis_chart(d,x,y,374,154,title,'mm' if k==6 else '°',a,b,t,(0,t[-1]),starts))
    if scene.through:
        label(d,1560,132,'预测越过基面',16,ORANGE,False,'rm')
    label(d,30,946,'横轴为同一记录时间。相机与状态按主机时间对齐，模型未配置碰撞几何。',15,SUB)
    label(d,1567,946,'PiPER H   /   FREE V2     ·     17 ms',15,SUB,anchor='rm')
    cur=-1;img=None; err=None
    shots=[len(T)//3] if preview else range(len(T))
    def closepipe(proc):
        if proc.poll() is None:
            proc.terminate()
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill();proc.wait()
    try:
        for i in shots:
            j=int(js[i]);desired=int(ii[i])
            while cur<desired:
                packet=rd.stdout.read(504*280*3)
                require(len(packet)==504*280*3,'truncated camera video')
                img=Image.frombytes('RGB',(504,280),packet)
                cur+=1
            canvas=base.copy()
            d=ImageDraw.Draw(canvas)
            label(d,1566,38,f'{T[i]:05.2f}  /  {t[-1]:05.2f} s',28,'white',True,anchor='rm')
            d.rectangle((1258,66,1567,71),fill='#486173')
            d.rectangle((1258,66,int(1258+309*T[i]/t[-1]),71),fill='#68d7c9')
            if usable[i] and img is not None:
                canvas.paste(img,(28,159))
            else:
                label(d,280,280,'当前无同步帧',20,SUB,anchor='mm')
            canvas.paste(scene.draw(tr['state'][j]),(548,159))
            good=bool(np.isfinite(pred[j]).all())
            if good:
                canvas.paste(scene.draw(pred[j]),(1068,159))
            else:
                label(d,1320,340,'无连续预测  ·  本段未计分',22,SUB,anchor='mm')
            if good and not starts[j]:
                txt1=f'{delta[j,:6].mean():.3f}°'
                txt2=f'{delta[j,6]/2:.3f} mm'
            else:
                txt1=txt2='—'
            label(d,44,508,txt1,28,DARK,True)
            label(d,304,508,txt2,28,DARK,True)
            if good:
                n=int(np.count_nonzero(starts[:j+1]))
                rect(d,(1081,171,1197,205),'#193c51',8)
                label(d,1139,188,f'第 {n} 段',17,'white',True,'mm')
            for k,(left,right,top,bottom,lo,hi) in enumerate(limits):
                px=int(left+(right-left)*t[j]/t[-1])
                d.line((px,top,px,bottom),fill='#3f5868',width=2)
                values=[(real[j,k],TEAL),(sim[j,k],ORANGE)] if k<7 else [(delta[j,:6].mean(),ORANGE)]
                for value,col in values:
                    if np.isfinite(value):
                        py=int(top+(hi-value)/(hi-lo)*(bottom-top))
                        d.ellipse((px-5,py-5,px+5,py+5),fill=col,outline='white',width=1)
            if i==len(T)//3:
                canvas.save(dst.with_suffix('.png'))
            if not preview:wr.stdin.write(canvas.tobytes())
            if i%120==0:print(key,i,len(T),flush=True)
    finally:
        scene.close()
        closepipe(rd)
        if not preview:
            wr.stdin.close()
            result=wr.wait(timeout=60)
    if preview:return
    require(result==0,'video encoder')
    probe=json.loads(subprocess.check_output([str(TOOLS/'bin/ffprobe'),'-v','error','-select_streams','v:0',
                  '-count_frames','-show_entries','stream=nb_read_frames,width,height,duration,codec_name',
                  '-of','json',str(stage)],env=FFENV))['streams'][0]
    require(int(probe['nb_read_frames'])==len(T) and probe['width']==W and probe['height']==H,'bad export')
    stage.replace(dst)
    receipt=dict(file=dst.name,sha256=sha(dst),trial=key,epoch_zero_based=ep,track=tag,probe=probe,
                 paired_camera_frames=int(usable.sum()),missing_camera_frames=int((~usable).sum()),
                 predicted_frames=int(np.isfinite(pred[js]).all(axis=1).sum()),restart_count=int(starts.sum()),
                 camera_age_ms_max=float(np.max(ages[usable])/1.e6),source_predictions_sha256=sha(src))
    dump(dst.with_suffix('.json'),receipt)
    print(receipt,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run')
    p.add_argument('key',choices=TASKS)
    p.add_argument('tag')
    p.add_argument('epoch',type=int,help='zero based')
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    video(ROOT/a.run,a.key,a.tag,a.epoch,a.preview)

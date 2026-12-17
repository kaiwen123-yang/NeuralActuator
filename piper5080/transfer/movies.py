"""Camera + measured reconstruction + scratch vs transfer. All output stays local."""
import argparse, itertools, json, math, os, subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw
from render import arrays, Scene, TOOLS, FFENV, label, rect, FPS, TASKS
from plant import pack
from recordings import ROOT,require,sha,dump
from snapshot import read
from report import REPORT, RUN, OLD, R2, archived
from compare_movie import method_err

OUTPUT=ROOT.parent/'deliverablesB'
CANVAS=(1920,1080)
INK='#112c40';BLUE='#245580';SUB='#465f73';LINE='#d5e1eb';BG='#edf3f7'
A='#c44817';B='#007974';ICE='#bcd6df';PALETTE=(A,B)
LEFT=(30,500,970,1440)
TITLES={'circle_cw_05':'顺时针画圆','pick_empty_08':'空中模拟抓放','extend_03':'前伸与收回','jaw_03':'夹爪独立开合'}
NAMES={'circle_cw_05':'01_circle','extend_03':'02_extend','jaw_03':'03_jaw','pick_empty_08':'04_pick'}
FFMPEG=str(TOOLS/'bin/ffmpeg')
PROBE=str(TOOLS/'bin/ffprobe')

def camera(scene,poses):
    # One stationary projection on all three columns throughout the file.
    # Compute an enclosing frustum from transformed mesh-box corners, including A divergences.
    scene.cam.azimuth=111.;scene.cam.elevation=-30.
    a,e=np.radians([scene.cam.azimuth,scene.cam.elevation])
    forward=np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])
    right=np.array([np.sin(a),-np.cos(a),0.])
    axes=np.stack((right,np.cross(right,forward),forward))
    box=scene.m.geom_aabb[-11:]
    signs=np.array(list(itertools.product((-1.,1.),repeat=3)))
    corners=box[:,:3,None]+signs.T[None,...]*box[:,3:,None]
    world=[]
    for q in np.unique(poses[np.isfinite(poses).all(1)],axis=0):
        scene.d.qpos[:]=pack(q)
        mj.mj_forward(scene.m,scene.d)
        rot=scene.d.geom_xmat[-11:].reshape(-1,3,3)
        world.append((rot@corners+scene.d.geom_xpos[-11:,:,None]).transpose(0,2,1).reshape(-1,3))
    pts=np.vstack(world)
    uvz=pts@axes.T
    s=np.tan(np.radians(scene.m.vis.global_.fovy*.5))*np.array([504/382,1.])*.9
    lo=np.min(uvz[:,:2]+s*uvz[:,2:3],0)
    hi=np.max(uvz[:,:2]-s*uvz[:,2:3],0)
    depth=uvz[:,2].mean()
    dist=max(float(np.max((hi-lo)/(2*s)))+depth,depth-uvz[:,2].min()+.12)
    center=np.r_[(hi+lo)/2,depth]
    require(np.all(np.abs(uvz[:,:2]-center[:2])<=(uvz[:,2:3]-depth+dist)*s+1e-7),'frustum too small')
    scene.cam.lookat[:]=axes.T@center;scene.cam.distance=dist
    if pts[:,2].min()<-.005:
        scene.m.geom_rgba[0,3]=.32;scene.m.geom_rgba[1:-11,3]=.25
    return dict(azimuth=111,elevation=-30,distance=dist,lookat=scene.cam.lookat.tolist())

def plot(d,x,title,unit,t,y,start):
    rect(d,(x,632,x+920,1005),r=13)
    label(d,x+24,668,title,24,INK,True)
    label(d,x+891,668,unit,19,SUB,anchor='rm')
    left,right,top,bottom=x+69,x+880,718,948
    xx=left+t/t[-1]*(right-left)
    # Separate linear y scales, with exact zero origin, no clipping or smoothing.
    topval=max(4,math.ceil(float(np.nanmax(y))/4/5)*5)*4
    for v in np.linspace(0,topval,5):
        yp=bottom-(bottom-top)*v/topval
        d.line((left,yp,right,yp),fill=LINE,width=1)
        label(d,left-11,yp,f'{v:.0f}',17,SUB,anchor='rm')
    active=np.isfinite(y[0])
    gap=~active&~start
    for k in np.where(gap)[0]:
        d.rectangle((xx[k],top,xx[min(k+1,len(t)-1)],bottom),fill='#eff3f5')
    for px in xx[start]:
        for yp in range(top,bottom,9):d.line((px,yp,px,yp+4),fill='#8da5b5',width=1)
    for v in np.linspace(0,t[-1],6):
        px=left+v/t[-1]*(right-left)
        label(d,px,976,f'{v:.1f} s',16,SUB,anchor='mm')
    for series,col in zip(y,PALETTE):
        pts=[]
        for i,err in enumerate(series):
            if not np.isfinite(err):
                if len(pts)>1:d.line(pts,col,width=3,joint='curve')
                pts=[]
            else:pts.append((xx[i],bottom-(bottom-top)*err/topval))
        if len(pts)>1:d.line(pts,col,width=3,joint='curve')
    return xx,top,bottom,topval

def template(key,step,t,errors,starts,mean):
    mode,title,_=TASKS[key]
    bg=Image.new('RGB',CANVAS,BG)
    d=ImageDraw.Draw(bg)
    d.rectangle((0,0,1919,95),fill=INK)
    label(d,32,34,f'PiPER H     /     {title} · {TITLES[key]}',32,'white',True)
    label(d,34,73,f'空载测试     /     {key}     /     单步 17 ms',18,ICE)
    label(d,1442,34,'NeuralActuator    ·    同一段实机记录',23,'white',True,'rm')
    label(d,1442,71,'RTX 5080 Laptop     /     分段滚动预测',17,ICE,False,'rm')
    lab='迁移初值' if step==0 else f'迁移微调    ·    {step} 次更新'
    for x,i,(txt,col) in zip(LEFT,('01','02','A','B'),[
        ('实机腕部相机',INK),('实测关节角回放',BLUE),('从头训练    ·    501 次更新',A),(lab,B)]):
        rect(d,(x,115,x+450,571))
        rect(d,(x+15,127,x+63,159),col,6)
        label(d,x+39,143,i,18,'white',True,'mm')
        label(d,x+76,143,txt,22,col,True)
    label(d,49,455,'腕部实拍仅显示夹爪和工作台',20,INK,True)
    label(d,49,496,'右侧三列使用同一模型和相同视角',18,SUB)
    label(d,49,537,'缺少相机画面时留空，不跨断点插值',17,SUB)
    label(d,518,530,'实测夹爪总开度',18,SUB)
    label(d,518,554,'当前连续段',18,SUB)
    for x,i in zip(LEFT[2:],(0,1)):
        label(d,x+16,527,'本条六轴平均误差',17,SUB)
        label(d,x+232,527,'本条单指平均误差',17,SUB)
        label(d,x+16,553,f'{mean[i,0]:.3f}°',22,PALETTE[i],True)
        label(d,x+232,553,f'{mean[i,1]:.3f} mm',22,PALETTE[i],True)
    label(d,33,601,'各时刻与实测值的绝对偏差',22,INK,True)
    for col,tx,x in [(A,'A   从头训练',445),(B,'B   权重迁移',720)]:
        d.line((x,601,x+52,601),fill=col,width=5)
        label(d,x+67,601,tx,20,col,True)
    label(d,1887,601,'竖虚线表示重置起点，灰色区域不计分',18,SUB,anchor='rm')
    panels=[plot(d,x,text,unit,t,errors[:,k,:],starts) for k,(x,text,unit) in enumerate(
          [(30,'六个旋转关节的平均绝对偏差','度  (°)'),(970,'单指位置的绝对偏差','毫米  (mm)')])]
    label(d,32,1045,'模型使用实录目标、电流、电压和温度。每段从实测姿态开始，之后只用预测状态递推。',18,SUB)
    label(d,1887,1045,'离线仿真未启用碰撞，预测可能越过基面。',18,SUB,anchor='rm')
    return bg,panels

def probe(file,count):
    data=json.loads(subprocess.check_output([PROBE,'-v','error','-select_streams','v:0',
        '-count_frames','-show_entries','stream=nb_read_frames,width,height,duration,codec_name,avg_frame_rate',
        '-of','json',str(file)],env=FFENV))['streams'][0]
    require(int(data['nb_read_frames'])==count and data['codec_name']=='h264'
        and data['avg_frame_rate']==str(FPS)+'/1' and (data['width'],data['height'])==CANVAS
        and abs(float(data['duration'])-count/FPS)<.02,'video verification')
    return data

def film(key,step,preview):
    mode=TASKS[key][0]
    name=NAMES[key]
    path=ROOT/'previews' if preview else OUTPUT
    path.mkdir(parents=True,exist_ok=True)
    target=path/(name+'.mp4')
    prefix=path/(name+'.partial.mp4')
    receipt=path/(name+'.json')
    old=OLD/mode/'at_000500.npz';new=RUN/mode/f'at_{step:06d}.npz'
    require(sha(old)==read(R2/'pause.json')['groups'][mode]['hash_sha256'][old.name],'A prediction source')
    if not preview:
        require(step==500 and read(RUN/mode/'finish.json')['updates']==500,'use the final transfer')
        require(sha(new)==read(REPORT/'checks_500.json')[mode]['prediction_sha256'],'B prediction source')
        require(not target.exists() and not prefix.exists(),'never overwrite a film')
    tr,y,starts,_,clock=arrays(new,key)
    _,base,st,_,cam=arrays(old,key)
    require(np.array_equal(st,starts) and np.array_equal(clock,cam),'time alignment')
    refs=archived(mode,step)
    errors=np.stack([method_err(z,tr,starts,refs[k]['tasks'][key]) for k,z in [('A',base),('B',y)]])
    mean=np.nanmean(errors,axis=2)
    ts=tr['t'];t=(ts-ts[0])*1e-9
    frame=np.arange(int(t[-1]*FPS)+1)/FPS
    master=ts[0]+np.rint(frame*1e9).astype('int64')
    jj=ts.searchsorted(master,'right')-1
    ii=clock.searchsorted(master,'right')-1
    ages=master-clock[np.maximum(ii,0)]
    valid=(ii>=0)&(ages<=150_000_000)
    require(np.all(ages[valid]>=0) and np.all(ts[jj]<=master),'future camera or encoder')
    bg,panels=template(key,step,t,errors,starts,mean)
    scene=Scene()
    framing=camera(scene,np.vstack([tr['state'][jj],base[jj],y[jj]]))
    sensor=ROOT.parent/'private/rgb'/key/'wrist.mp4'
    require(sensor.is_file(),'missing wrist stream')
    rd=subprocess.Popen([FFMPEG,'-nostdin','-v','error','-threads','1','-i',str(sensor),'-vf',
        'crop=432:240:104:240,scale=450:250','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],
        stdout=subprocess.PIPE,env=FFENV)
    if not preview:
        wr=subprocess.Popen([FFMPEG,'-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1920x1080','-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-crf','16',
            '-threads','2','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(prefix)],
             stdin=subprocess.PIPE,env=FFENV)
    segment=np.cumsum(starts)
    cur=-1;image=None;cache={}
    good=np.flatnonzero(valid&np.isfinite(errors[0,0,jj]))
    poster=int(good[np.argmin(np.abs(good-len(frame)*.39))])
    try:
        for i in ([poster] if preview else range(len(frame))):
            j=jj[i]
            while cur<ii[i]:
                packet=rd.stdout.read(450*250*3)
                require(len(packet)==450*250*3,'short wrist footage')
                image=Image.frombytes('RGB',(450,250),packet)
                cur+=1
            pic=bg.copy();d=ImageDraw.Draw(pic)
            label(d,1886,38,f'{frame[i]:05.2f}   /   {t[-1]:05.2f} s',30,'white',True,'rm')
            d.rectangle((1530,69,1886,74),fill='#476679')
            d.rectangle((1530,69,int(1530+356*frame[i]/t[-1]),74),fill='#5cdec9')
            if valid[i]:pic.paste(image,(30,172))
            else:label(d,255,298,'未找到同步相机帧',20,SUB,anchor='mm')
            for x,q in zip(LEFT[1:],[tr['state'][j],base[j],y[j]]):
                if np.isfinite(q).all():
                    key0=q.tobytes()
                    if x not in cache or cache[x][0]!=key0:
                        view=scene.draw(q).resize((450,341),Image.Resampling.LANCZOS)
                        cache[x]=(key0,view)
                    pic.paste(cache[x][1],(x,172))
                else:label(d,x+225,339,'无有效预测',21,SUB,anchor='mm')
            label(d,931,530,f"{2000*tr['state'][j,6]:.2f} mm",18,INK,True,'rm')
            seg=f'{segment[j]}  /  {starts.sum()}' if np.isfinite(y[j]).all() else '缺口'
            label(d,931,554,seg,18,INK,True,'rm')
            for k,(xx,top,bot,topval) in enumerate(panels):
                px=int(xx[j]);d.line((px,top,px,bot),fill=INK,width=2)
                for a,(v,col) in enumerate(zip(errors[:,k,j],PALETTE)):
                    instant=f'{v:.2f}' if np.isfinite(v) else '—'
                    label(d,LEFT[2*k]+462+156*a,668,'AB'[a]+'   '+instant,20,col,True)
                    if np.isfinite(v):
                        py=int(bot-(bot-top)*v/topval)
                        d.ellipse((px-6,py-6,px+6,py+6),fill=col,outline='white',width=2)
            if i==poster:pic.save(path/(name+'.png'))
            if not preview:wr.stdin.write(pic.tobytes())
            if i%150==0:print(key,i,len(frame),flush=True)
    finally:
        scene.close()
        if rd.poll() is None:rd.terminate()
        try:rd.wait(timeout=5)
        except subprocess.TimeoutExpired:
            rd.kill();rd.wait()
        if not preview:
            wr.stdin.close()
            require(wr.wait(timeout=70)==0,'ffmpeg encode')
    if preview:return
    metadata=probe(prefix,len(frame))
    prefix.replace(target)
    record=dict(file=target.name,trial=key,group=mode,probe=metadata,frames=len(frame),missing_camera=int((~valid).sum()),
        max_camera_age_ms=float(ages[valid].max()/1e6),segments=int(starts.sum()),scored_steps=refs['B']['tasks'][key]['n'],
        A_arm_and_finger=mean[0].tolist(),B_arm_and_finger=mean[1].tolist(),A_updates=501,B_updates=500,
        A_prediction=sha(old),B_prediction=sha(new),camera=framing,sha256=sha(target))
    dump(receipt,record)
    print('verified',record['file'],record['sha256'],flush=True)

def join():
    clips=[read(OUTPUT/(s+'.json')) for s in NAMES.values()]
    for x in clips:require(sha(OUTPUT/x['file'])==x['sha256'],'changed clip')
    target=OUTPUT/'PiPER_H_A_vs_B.mp4'
    require(not target.exists(),'preserve previous export')
    source=ROOT/'combine.txt'
    source.write_text(''.join("file '"+str(OUTPUT/x['file'])+"'\n" for x in clips))
    tmp=OUTPUT/'combined.partial.mp4'
    subprocess.run([FFMPEG,'-nostdin','-v','error','-n','-f','concat','-safe','0','-i',str(source),
                '-c','copy','-movflags','+faststart',str(tmp)],env=FFENV,check=True)
    info=probe(tmp,sum(x['frames']for x in clips))
    tmp.replace(target)
    payload=dict(file=target.name,probe=info,clips=clips,sha256=sha(target))
    dump(OUTPUT/'videos.json',payload);dump(REPORT/'videos.json',payload)
    print('complete',info,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trial',choices=[*NAMES,'join','preview'])
    p.add_argument('--preview-step',type=int,default=0)
    a=p.parse_args()
    if a.trial=='join':join()
    elif a.trial=='preview':
        for name in NAMES:film(name,a.preview_step,True)
    else:film(a.trial,500,False)

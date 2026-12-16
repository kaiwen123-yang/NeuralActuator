"""Local four-panel comparison. Consumes only fixed predictions, camera and state records."""
from pathlib import Path
import argparse, json, subprocess
import numpy as np
from PIL import Image, ImageDraw
from render import (TASKS, TOOLS, FFENV, FPS, OUT, DARK, SUB, BG, TEAL, ORANGE,
                    label, rect, arrays, Scene, ROOT, require, sha, dump)

W,H = 1920,1080
HERE = Path(__file__).resolve().parent.parent/'reports/piper5080-r2/diagnostics'
X = [30,500,970,1440]
CASES = ['circle_cw_05','pick_empty_08']
COLORS = [TEAL,ORANGE]

def position(scale,z):
    return scale[1] - (np.log10(np.maximum(z,.001))+3)/5.2*(scale[1]-scale[0])

def lineplot(d,x,caption,unit,t,arr,starts):
    rect(d,(x,645,x+920,1011))
    label(d,x+22,681,caption,24,DARK,True)
    label(d,x+895,681,unit+'    /    对数刻度',18,SUB,anchor='rm')
    a,b=x+92,x+889
    top,bot=728,956
    xx=a+(b-a)*t/t[-1]
    for v in (.001,.01,.1,1,10,100):
        yy=position((top,bot),v)
        d.line((a,yy,b,yy),fill='#d9e3e8',width=1)
        label(d,a-12,yy,('≤' if v==.001 else '')+('%g'%v),16,SUB,anchor='rm')
    for s in np.linspace(0,t[-1],6):
        px=a+(b-a)*s/t[-1]
        label(d,px,983,f'{s:.1f} s',16,SUB,anchor='mm')
    for px in xx[starts]:d.line((px,top,px,bot),fill='#bdcdd5',width=2)
    for j,col in enumerate(COLORS):
        yy=position((top,bot),arr[j])
        pts=[]
        for u,v in zip(xx,yy):
            if not np.isfinite(v):
                if len(pts)>1:d.line(pts,fill=col,width=3,joint='curve')
                pts=[]
            else:
                require(top<=v<=bot,'plot range')
                pts.append((int(u),int(v)))
        if len(pts)>1:d.line(pts,fill=col,width=3,joint='curve')
    return xx,top,bot

def method_err(y,tr,starts,ref):
    e=np.abs(y-tr['state'])*np.array([180/np.pi]*6+[1000.])
    e[starts]=np.nan
    ok=np.isfinite(e).all(1)
    require(ok.sum()==ref['n'] and np.allclose(e[ok].mean(0),ref['mae'],rtol=1e-8,atol=1e-8),'MAE mismatch')
    return np.vstack([e[:,:6].mean(1),e[:,6]])

def clip(key,run,ep,wr,out,preview):
    group,mode,task=TASKS[key]
    p=HERE.parent/f'e{ep:06d}'
    net=ROOT/run/group/f'at_{ep:06d}.npz'
    pd=ROOT/f'{group}_gpu_mjx_nominal_pd.npz'
    require(json.loads((p/'checkpoint.json').read_text())['tracks'][group]['prediction_sha256']==sha(net),'prediction hash')
    tr,y,starts,_,clock=arrays(net,key)
    _,base,st,_,cam=arrays(pd,key)
    require(np.array_equal(st,starts) and np.array_equal(clock,cam),'unequal starts')
    ref1=json.loads((p.parent/f'{group}_gpu_mjx.json').read_text())['nominal_pd']['segmented']['tasks'][key]
    ref2=json.loads((p/f'{group}_scores.json').read_text())['scores']['segmented']['tasks'][key]
    errors=np.stack([method_err(base,tr,st,ref1),method_err(y,tr,starts,ref2)])
    mean=np.nanmean(errors,axis=2)
    ts=tr['t']
    t=(ts-ts[0])*1e-9
    frame=np.arange(int(t[-1]*FPS)+1)/FPS
    master=ts[0]+np.rint(frame*1e9).astype('int64')
    jj=ts.searchsorted(master,'right')-1
    ii=clock.searchsorted(master,'right')-1
    ages=master-clock[np.maximum(ii,0)]
    valid=(ii>=0)&(ages<=150_000_000)
    scene=Scene()
    scene.fit(np.concatenate([tr['state'][jj],base[jj],y[jj]]))
    source=ROOT.parent/'private/rgb'/key/'wrist.mp4'
    rd=subprocess.Popen([str(TOOLS/'bin/ffmpeg'),'-nostdin','-v','error','-threads','1','-i',str(source),
             '-vf','crop=432:240:104:240,scale=450:250','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],
             stdout=subprocess.PIPE,env=FFENV)
    backdrop=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(backdrop)
    d.rectangle((0,0,W,95),fill=DARK)
    label(d,33,33,f'PiPER H     /     {mode}   ·   {task}',31,'white',True)
    label(d,34,73,f'测试轨迹    {key}      /      采样间隔  17 ms      /      空载',18,'#c5d8e6')
    label(d,1455,34,f'NeuralActuator     第 {ep:,} 轮',24,'#ffd2a8',True,'rm')
    label(d,1455,71,'个人 RTX 5080   ·   原始权重   ·   离线分段预测',18,'#c5d8e6',False,'rm')
    titles=['腕部相机实拍','实测关节角回放','名义 PD 仿真','NeuralActuator 预测']
    for i,x in enumerate(X):
        rect(d,(x,114,x+450,577))
        label(d,x+18,143,f'0{i+1}    {titles[i]}',23,[DARK,DARK,TEAL,ORANGE][i],True)
    label(d,49,457,'左侧为实机夹爪与工作台的局部画面',20,DARK,True)
    label(d,49,494,'右侧三列使用相同的三维模型与视角',18,SUB)
    label(d,49,537,'相机缺帧处留空，预测断点处重新初始化',17,SUB)
    label(d,520,533,'实测总开度',18,SUB)
    label(d,520,559,'当前连续段',18,SUB)
    for i,x in enumerate(X[2:]):
        label(d,x+16,531,'本条六轴平均误差',17,SUB)
        label(d,x+235,531,'本条单指平均误差',17,SUB)
        label(d,x+16,556,f'{mean[i,0]:.4f}°',21,COLORS[i],True)
        label(d,x+235,556,f'{mean[i,1]:.4f} mm',21,COLORS[i],True)
    label(d,32,611,'各时刻相对实测的绝对误差',23,DARK,True)
    for x,col,txt in [(468,TEAL,'名义 PD'),(698,ORANGE,'NeuralActuator')]:
        d.line((x,611,x+52,611),fill=col,width=5)
        label(d,x+64,611,txt,20,col,True)
    label(d,1887,611,'灰线表示分段起点    ·    每格相差 10 倍    ·    底线合并显示 0 至 0.001',18,SUB,anchor='rm')
    limits=[lineplot(d,x,title,unit,t,errors[:,k,:],starts) for k,(x,title,unit) in enumerate(
            [(30,'六个旋转关节的平均绝对误差','度'),(970,'单指位置绝对误差','毫米')])]
    label(d,33,1046,'PD 使用记录目标及名义动力学补偿。神经模型另用实录电流、电压与温度。离线结果未用于控制实机。',18,SUB)
    label(d,1887,1046,'仿真未启用碰撞，预测可能越过基面。',18,SUB,anchor='rm')
    n=-1
    rgb=None
    segment=np.cumsum(starts)
    frame_ids=[len(frame)//3] if preview else range(len(frame))
    try:
        for i in frame_ids:
            j=jj[i]
            while n<ii[i]:
                packet=rd.stdout.read(450*250*3)
                require(len(packet)==450*250*3,'short camera stream')
                rgb=Image.frombytes('RGB',(450,250),packet)
                n+=1
            pic=backdrop.copy()
            d=ImageDraw.Draw(pic)
            label(d,1886,38,f'{frame[i]:05.2f}   /   {t[-1]:05.2f} s',30,'white',True,'rm')
            d.rectangle((1530,69,1886,74),fill='#476679')
            d.rectangle((1530,69,int(1530+356*frame[i]/t[-1]),74),fill='#5cdec9')
            if valid[i]:pic.paste(rgb,(30,172))
            else:label(d,255,298,'未找到同步相机帧',20,SUB,anchor='mm')
            for x,q in zip(X[1:],[tr['state'][j],base[j],y[j]]):
                if np.all(np.isfinite(q)):
                    pic.paste(scene.draw(q).resize((450,341),Image.Resampling.LANCZOS),(x,172))
                else:label(d,x+225,339,'无有效预测',21,SUB,anchor='mm')
            label(d,927,533,f"{2000*tr['state'][j,6]:.2f} mm",19,DARK,True,'rm')
            seg=f'{segment[j]}  /  {starts.sum()}' if np.isfinite(y[j]).all() else '缺口'
            label(d,927,559,seg,18,DARK,True,'rm')
            for k,(xx,top,bot) in enumerate(limits):
                px=int(xx[j])
                d.line((px,top,px,bot),fill='#253f51',width=2)
                for v,col in zip(errors[:,k,j],COLORS):
                    if np.isfinite(v):
                        py=int(position((top,bot),v))
                        d.ellipse((px-6,py-6,px+6,py+6),fill=col,outline='white',width=2)
            if i==len(frame)//3:pic.save(out/f'{key}.png')
            if not preview:wr.stdin.write(pic.tobytes())
            if i%150==0:print(key,i,len(frame),flush=True)
    finally:
        scene.close()
        if rd.poll() is None:rd.terminate()
        try:rd.wait(timeout=3)
        except subprocess.TimeoutExpired:
            rd.kill();rd.wait()
    return dict(trial=key,frames=len(frame),missing_camera=int((~valid).sum()),segments=int(starts.sum()),
                scored_steps=ref1['n'],pd_mae_deg_mm=mean[0].tolist(),net_mae_deg_mm=mean[1].tolist(),
                pd_sha256=sha(pd),net_sha256=sha(net))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('epoch',type=int)
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    out=OUT/f'comparison_{args.epoch:06d}'
    out.mkdir(exist_ok=True)
    file=out/'PiPER_H_comparison.mp4'
    temp=out/'staging.mp4'
    wr=None
    if not args.preview:
        require(not file.exists() and not temp.exists(),'keep previous movies')
        wr=subprocess.Popen([str(TOOLS/'bin/ffmpeg'),'-nostdin','-v','error','-n',
            '-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','pipe:0',
            '-an','-c:v','libx264','-crf','17','-threads','3','-preset','veryfast',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],stdin=subprocess.PIPE,env=FFENV)
    try:records=[clip(k,args.run,args.epoch,wr,out,args.preview) for k in CASES]
    finally:
        if wr:
            wr.stdin.close()
            require(wr.wait(timeout=90)==0,'ffmpeg encode')
    if args.preview:return
    probe=json.loads(subprocess.check_output([str(TOOLS/'bin/ffprobe'),'-v','error','-select_streams','v:0',
        '-count_frames','-show_entries','stream=nb_read_frames,width,height,duration,codec_name',
        '-of','json',str(temp)],env=FFENV))['streams'][0]
    require(int(probe['nb_read_frames'])==sum(z['frames'] for z in records) and probe['width']==W
           and probe['height']==H and probe['codec_name']=='h264','verification failed')
    temp.replace(file)
    result=dict(file=file.name,epoch=args.epoch,sha256=sha(file),clips=records,probe=probe)
    dump(out/'receipt.json',result)
    dump(HERE/f'movie_{args.epoch:06d}.json',result)
    print(result,flush=True)

if __name__=='__main__':main()

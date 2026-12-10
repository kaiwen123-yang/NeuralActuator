"""Combine published NAD footage with the two-panel rollout plots. No time alignment is inferred."""
from pathlib import Path
import sys, json, subprocess, hashlib, os
import cv2
import numpy as np
from PIL import Image,ImageDraw
from inventory import save
from video import txt,FPS,A,S,INK,BG
cv2.setNumThreads(2)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def make(run,src,dest):
    cam=run/'camera'
    dest.mkdir(exist_ok=True,parents=True)
    sources={x['task']:x for x in json.loads((src/'camera_sources.json').read_text())['sources']}
    clips=json.loads((src/'segments.json').read_text())
    checked=json.loads((src/'playback.json').read_text())
    chapters=[]; n=0
    output=dest/'omx_camera.mp4'
    proc=subprocess.Popen(['ffmpeg','-y','-nostdin','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
        '-video_size','1792x720','-framerate',str(FPS),'-i','-','-an','-c:v','libx264','-threads','5','-crf','21',
        '-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
    try:
        for clip,meta in clips.items():
            render=src/(clip+'.mp4')
            assert sha(render)==checked[clip]['sha256']
            cap=cv2.VideoCapture(str(render))
            for job in meta['segments']:
                task=job['task'];info=sources[task]
                file=cam/(task+'.mp4')
                assert sha(file)==info['sha256'] and info['audio_streams']==0
                raw=cv2.VideoCapture(str(file))
                k=int(info['video']['nb_frames']);length=float(info['video']['duration'])
                print(task,job['frames'],k,flush=True)
                assert cap.isOpened() and raw.isOpened()
                idx=-1
                chapters.append(dict(task=task,start_s=n/FPS,video_duration_s=job['frames']/FPS,camera_original_s=length,
                                     telemetry_span_s=job['span_s'],source_frames=k,output_frames=job['frames']))
                field=Image.new('RGB',(512,720),BG);g=ImageDraw.Draw(field)
                g.rectangle((0,0,511,5),fill=A);g.rectangle((510,6,511,719),fill='#c6d4df')
                txt(g,25,34,'NAD    /    相机实拍',26)
                txt(g,25,76,f'{len(chapters):02d}  /  09',20,A)
                txt(g,25,561,'实拍与遥测未逐帧同步',22,INK)
                txt(g,25,600,'两侧按各自片段进度并排展示。',18,S)
                txt(g,25,630,'位置误差与力误差只用右侧遥测和预测计算。',18,S)
                txt(g,25,689,'Zhiyang Dou et al.    /    NAD    ·    RSS 2026',15,S)
                for i in range(job['frames']):
                    target=round((k-1)*i/(job['frames']-1))
                    while idx<target:
                        ok,img=raw.read();idx+=1
                        if not ok:raise RuntimeError((task,idx))
                        if idx==target:camera=cv2.resize(img,(502,424),interpolation=cv2.INTER_AREA)
                    ok,right=cap.read()
                    assert ok and right.shape[:2]==(720,1280)
                    left=field.copy();g=ImageDraw.Draw(left)
                    txt(g,480,76,f'{idx/24:05.2f} / {length:05.2f} s',20,A,'rm')
                    arr=np.array(left)
                    arr[100:524,4:506,:]=camera[:,:,::-1]
                    proc.stdin.write(np.concatenate([arr,right[:,:,::-1]],axis=1).tobytes())
                    n+=1
                raw.release()
            assert not cap.read()[0]
            cap.release()
    finally:
        proc.stdin.close()
        if proc.wait():raise RuntimeError('FFmpeg encode failed')
    assert len(chapters)==9 and n==2290
    data=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries',
        'stream=codec_name,width,height,nb_read_frames,pix_fmt,avg_frame_rate,duration','-of','json',str(output)]))['streams']
    assert len(data)==1 and int(data[0]['nb_read_frames'])==n and data[0]['codec_name']=='h264'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(output),'-f','null','-'],check=True)
    save(dest/'camera_playback.json',dict(stream=data[0],sha256=sha(output),bytes=output.stat().st_size,
         mapping='Visual comparison by normalized progress only. Original clocks differ. No synchronization or analysis using camera frames.',
         chapters=chapters,full_decode='pass'))
    print(data,n,output.stat().st_size)
if __name__=='__main__':make(*(Path(s).resolve() for s in sys.argv[1:]))

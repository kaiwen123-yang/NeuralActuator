"""Pin and verify just the nine NAD test recordings used for the additional qualitative comparison."""
from pathlib import Path
import hashlib, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import yaml
from prepare import acquire
from inventory import save
NAD='88838bce278e381a830a71af83e27dfbb1dac414'
BASE='https://huggingface.co/datasets/frankzydou/NAD'
def fetch(run,dst):
    prefix=run.parent/'records'
    src=run/'upstream/NeuralActuator'
    cam=run/'camera'
    cam.mkdir(exist_ok=True)
    args=['curl','-fsSL','--http1.1','--retry-all-errors','--retry','4']
    acquire(prefix/'nad-assets.json',args+[f'https://huggingface.co/api/datasets/frankzydou/NAD/revision/{NAD}?blobs=true'])
    card=json.loads((prefix/'nad-assets.json').read_text())
    assert card['sha']==NAD and card['cardData']['license']=='mit'
    files={f['rfilename']:f for f in card['siblings']}
    items=[('no_load_no_gripper','backward_forward'),('weight_all','go_up_stay_400g'),('weight_all','pick_place_500g')]
    items.extend(('force_sensor',f'force_{a}_{s}') for a in 'xyz' for s in ['plus','minus'])
    def process(item):
        group,task=item
        c=yaml.safe_load((src/'configs'/f'{group}.yaml').read_text())['test_datasets'][task]
        raw=(src/c).read_bytes()
        git_id=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        if 'lfs' in files[c]:assert hashlib.sha256(raw).hexdigest()==files[c]['lfs']['sha256']
        else:assert files[c]['blobId']==git_id
        rel='videos/omx/'+c[5:-4]+'.mp4'
        ref=files[rel]
        h=ref['lfs']['sha256']
        file=cam/(task+'.mp4')
        print(task,ref['size'],flush=True)
        acquire(file,args+[f'{BASE}/resolve/{NAD}/{rel}'],h)
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
            'stream=codec_type,width,height,codec_name,nb_frames,duration,avg_frame_rate','-of','json',str(file)]))
        streams=probe['streams']
        v=next(s for s in streams if s['codec_type']=='video')
        assert file.stat().st_size==ref['size'] and float(v['duration'])>0
        return dict(group=group,task=task,csv=c,csv_git_blob=git_id,clip=rel,sha256=h,bytes=ref['size'],
                 video=v,audio_streams=sum(s['codec_type']=='audio' for s in streams))
    with ThreadPoolExecutor(3) as pool:entries=list(pool.map(process,items))
    save(dst,dict(dataset=BASE,revision=NAD,license='MIT',matching='relative path and exact CSV content, no shared clock',sources=entries))
if __name__=='__main__':fetch(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())

"""D54 isolated S1 environment and CPU evidence gates. No JAX initialization."""
from common import *
import importlib.metadata as md
import zipfile,shutil
BASE_DIR=ROOT/'s1-investigation'
OVERLAY=BASE_DIR/'versions/paper310'
PUB=PUBLIC/'parallel/s1-20261212'
OLD='S1-force_sensor-bn1cm4f2'
PRIOR='515af0af2478639c4a049dbcca126728c8f4610f5093a9997b7a5ae8f77706c6'
CFG='a09b50080df7d03b6e5a17f5920b720b1a3cb543a24debee0202f9d2119fbc9a'
DATA='285ca4b3a1d668024245a355e37c6a0d13b643890a50ed53280d82ceabdae9e4'
WHEELS={'mujoco':'47a89c371cc171a38eb6c03172aff2f905e54c1261d87b3575a9d77fe3a29a55',
        'mujoco-mjx':'ab7e92ababdbdb1b8202d27e428b266eda103466d8c30a234c34aa9c34a6dfa7'}
def previous():
    f=STATE/'jobs/S1.json'
    assert sha(f)==sha(PUBLIC/'r2/S1/manifest.json')==PRIOR
    m=read(f)
    assert m['status']=='failed' and m['nan_abort'] and not m['resource_exhausted'] and not m['training_verified']
    assert m['run_id']==OLD and m['upstream_commit']==REV and m['config_sha256']==CFG and m['dataset_sha256']==DATA
    assert sha(STATE/'freeze.txt')==m['environment_sha256']
    r=ROOT/'runs'/OLD
    assert read(r/'exit.json')['exit_code']==m['training_exit_code']==1 and sha(r/'original.yaml')==CFG
    assert sorted(p.name for p in (ROOT/'runs').glob('S1-*') if p!=r)==[]
    source_ok(r/'code/NeuralActuator')
    old_weights=tsv(PUBLIC/'parallel/expansion-20261212/S1-intermediate.tsv')
    assert len(old_weights)==4
    for x in old_weights:
        assert x['status']=='intermediate_only' and sha(ROOT/m['output_path']/x['file'])==x['sha256']
    return m
def environment():
    assert sys.flags.optimize==0 and sys.executable==str(ROOT/'py310/bin/python')
    assert os.environ['PYTHONPATH'].split(':')[0]==str(OVERLAY)
    assert all(not k.startswith('CUDA_MPS_') for k in os.environ) and not os.environ.get('NA96_COHORT')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ['JAX_PLATFORMS']=='cuda' and os.environ['JAX_PLATFORM_NAME']=='gpu'
    assert not any(k in os.environ for k in ('XLA_FLAGS','JAX_ENABLE_X64','JAX_DEFAULT_MATMUL_PRECISION','JAX_DISABLE_JIT','JAX_DEBUG_NANS','JAX_DEBUG_INFS'))
    assert not git(KIT,'status','--porcelain')
    source_ok()
    verified={}
    for name,digest in WHEELS.items():
        f,=(BASE_DIR/'versions/wheels').glob(name.replace('-','_')+'-3.10.0-*.whl')
        assert sha(f)==digest and md.version(name)=='3.10.0' and md.distribution(name).locate_file('')==OVERLAY
        count=0
        with zipfile.ZipFile(f) as wheel:
            for n in wheel.namelist():
                if n.endswith('/') or n.endswith('.dist-info/RECORD'):continue
                p=OVERLAY/n
                assert p.resolve()==p and p.is_relative_to(OVERLAY) and p.read_bytes()==wheel.read(n)
                count+=1
        verified[f.name]=dict(sha256=digest,verified_payload_files=count)
    sp.run([sys.executable,'-B','-m','pip','check'],check=True)
    packages=sp.check_output([sys.executable,'-B','-m','pip','list','--format=freeze','--disable-pip-version-check'],text=True)
    freeze=''.join(line+'\n' for line in packages.splitlines() if line.partition('==')[0] not in ('pip','wheel','setuptools'))
    ref=(STATE/'freeze.txt').read_text()
    for n in WHEELS:
        assert ref.count(n+'==3.17.0')==1
        ref=ref.replace(n+'==3.17.0',n+'==3.10.0')
    assert ref==freeze
    return freeze,verified
def release_check(v):
    assert v['mode']=='MJX rollout' and v['variant']=='release' and v['evaluation_exit_code']==0
    assert v['checkpoint_sha256']==read(STATE/'force_sensor.release.json')['ck']
    assert v['n_tasks']==12 and v['n_steps']==7798 and v['windows']==54
    assert v['paper_cells']==216 and not v['unavailable'] and v['eval_config_sha256']==CFG
    assert len(v['dev2_max_abs_delta'])==7 and all(0<=x<.01 for x in v['dev2_max_abs_delta'].values())
def cpu_checks(export=False):
    target=PUB/'cpu'
    if export:target.mkdir(parents=True,exist_ok=False)
    for d in ('inputs01','cpu02','paper01','epoch0old','lines317','lines310','streak317','streak310','release310b','cpuwindows'):
        assert (BASE_DIR/d/'exit').read_text().strip()=='0',d
    def save(name,obj):
        if export:write(target/name,obj)
        else:assert read(target/name)==obj
    def table(name,src):
        if export:shutil.copyfile(src,target/name)
        else:assert sha(src)==sha(target/name)
    ds=tsv(BASE_DIR/'inputs01/datasets.tsv')
    assert len(ds)==120 and sum(int(x['rows']) for x in ds)==74020 and not any(int(x['nonfinite']) for x in ds)
    table('datasets.tsv',BASE_DIR/'inputs01/datasets.tsv')
    table('batches.tsv',BASE_DIR/'inputs01/batches.tsv')
    save('decay-coordinate.json',read(BASE_DIR/'inputs01/decay-coordinate.json'))
    table('release-tasks.tsv',BASE_DIR/'release310b/summary/tasks.tsv')
    release=read(BASE_DIR/'release310b/summary/result.json');release_check(release)
    save('release.json',release)
    runs={}
    for version,d,tag in [('3.17.0','cpu02','317'),('3.10.0','paper01','310')]:
        orig=d=='cpu02'
        identity=read(BASE_DIR/d/'identity.json')
        assert identity['config_sha256']==CFG and identity['seed']==0 and identity['x64'] and identity['ratios_verified']==2446
        assert identity['raw_payload_sha256']==sha(ROOT/'runs'/OLD/'code/NeuralActuator/outputs/force_sensor_params_last.pkl')
        if orig:identity['versions_from_epoch0_control']=read(BASE_DIR/'epoch0old/identity.json')['versions']
        save(tag+'-identity.json',identity)
        rows=read(BASE_DIR/d/'gradients.json')
        if orig:rows+=read(BASE_DIR/'epoch0old/gradients.json')
        runs[tag]={i['epoch']:i for i in rows}
        assert all(i['aux_finite'] and i['cpu_loss'] is not None and i['batch']==32 and i['grad_inf']==0 for i in rows)
        assert all(bool(i['grad_nan'])==(orig and i['epoch']!=2244) for i in rows)
        save(tag+'-gradients.json',rows)
        save(tag+'-grad2445.json',read(BASE_DIR/d/'gradient-2445.json'))
        counter=read(BASE_DIR/d/'counter-mechanism.json')
        assert [x['prior_rejections'] for x in counter]==[0,199,200]
        assert [i['params_finite'] and i['next_finite'] for i in counter]==[True,True,not orig]
        save(tag+'-counter.json',counter)
        test=read(BASE_DIR/('lines'+tag)/'line-check.json')
        assert test['version']==version and test['sqrt_in_linesearch']==orig
        for x in test['result'].values():
            assert x['forward_finite'] and x['grad_nonfinite']==(6 if orig else 0)
            if orig:
                assert x['debug']['root_sqrt'] and x['debug']['linesearch']
                x['debug'].pop('detail',None)
        save(tag+'-line.json',test)
        path=BASE_DIR/('streak'+tag)
        streak=read(path/'streak.json')
        assert streak['version']==version and streak['batches_with_bad']==(201 if orig else 0)
        assert streak['total_nonfinite_samples']==(718 if orig else 0)
        save(tag+'-streak.json',streak)
        table(tag+'-substeps.tsv',path/'substeps.tsv')
    assert all(runs['317'][e]['cpu_loss']==runs['310'][e]['cpu_loss'] for e in [0,2244,2245,2445,2446])
    assert [r['state_sha256'] for r in tsv(target/'317-substeps.tsv')]==[r['state_sha256'] for r in tsv(target/'310-substeps.tsv')]
    win=read(BASE_DIR/'cpuwindows/cpu-windows.json')
    assert [i['window'] for i in win]==[128,256,320]
    assert all(i['batch']==32 and i['grad_finite'] and i['delta']>0 and i['all_finite'] and not i['rejections'] for i in win)
    save('cpu-windows.json',win)
    return {p.name:sha(p) for p in sorted(target.iterdir()) if p.is_file()}

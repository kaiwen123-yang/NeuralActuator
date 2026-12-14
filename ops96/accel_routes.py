"""Verify the live routing contracts in scratch space. No fake production tickets or GPU jobs."""
from common import *
from unittest.mock import patch
import os,tempfile,shutil
import accel_deliver as d
from preflight import link_inputs
from w1_parent import CK
def main():
    assert not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['JAX_PLATFORMS']=='cpu'
    checks=[]
    def reject(name,fn):
        try:fn()
        except (AssertionError,FileNotFoundError,ValueError,RuntimeError):
            checks.append(name);return
        raise AssertionError(name)
    frozen={k:sha(STATE/'jobs'/(k+'.json')) for k in d.CASES}
    for code in d.CASES:
        pid,ref=d.ISSUERS[code];key=code+'-abcde0123456'
        ext=ROOT/'kits'/('fill-'+ref[:12])
        slot=ext if code=='W2' else KIT
        source=read(d.AREA/'probes/W4-b9452a213882/shape/launch.json')
        proof={'architecture':d.compute_identity(),'freeze_sha256':d.DIGEST,'build':read(PUBLIC/'r0/jobs.json')[code]}
        with tempfile.TemporaryDirectory(dir=d.BASE) as folder,patch.object(d,'AREA',Path(folder)):
            home=Path(folder);parent=home/'probes'/key;shape=parent/'shape'
            shape.mkdir(parents=True,mode=0o700);link_inputs(shape)
            target=parent/'cache';tpath=home/'tickets'/(key+'.json')
            t=dict(action=code,key=key,parent_pid=pid,controller_commit=ref,git=d.REVISION,fraction=d.FRACTIONS[code])
            if code=='W2':
                t.update(certificate=sha(d.CERT),parent_sha256=d.BEST)
                (shape/'outputs').mkdir()
                shutil.copyfile(CK,shape/'outputs'/CK.name)
            write(tpath,t)
            src=dict(source,cwd=str(shape),cmd=[sys.executable,'-B',str(slot/'ops96/slot_probe.py'),code])
            src['env']=dict(src['env'],XLA_CLIENT_MEM_FRACTION=str(t['fraction']),JAX_COMPILATION_CACHE_DIR=str(target))
            def test():return d.route(code,key,proof)
            def launch(doc):write(shape/'launch.json',doc)
            launch(src)
            assert test()==target;checks.append(code+'_path')
            for k,v in [('JAX_PLATFORMS','cpu'),('CUDA_MPS_PIPE_DIRECTORY','other'),('NA96_EXPECTED_MJX','3.17.0'),
                 ('JAX_COMPILATION_CACHE_DIR',str(parent)),('XLA_CLIENT_MEM_FRACTION','0.01')]:
                launch(dict(src,env=dict(src['env'],**{k:v})));reject(code+'_'+k,test)
            launch(dict(src,resource=dict(src['resource'],driver='wrong')));reject(code+'_driver',test)
            launch(src);write(tpath,dict(t,controller_commit='wrong'));reject(code+'_controller',test)
            write(tpath,t)
            if code=='W2':
                write(tpath,dict(t,parent_sha256='wrong'));reject(code+'_parent',test)
                write(tpath,t)
                (shape/'outputs'/CK.name).write_bytes(b'isolated negative test')
                reject(code+'_corrupt_input',test)
                shutil.copyfile(CK,shape/'outputs'/CK.name)
            write(home/'events'/(key+'.allocated'),dict(only_test=True))
            reject(code+'_allocated',test)
    assert frozen=={k:sha(STATE/'jobs'/(k+'.json')) for k in d.CASES}
    print(now(),'passed',len(checks))
    write(d.OUT/'routes.json',dict(at=now(),cpu_only=True,tests=checks,source=REV,unmodified_pending_receipts=frozen,
             no_training_started=True,delivery_script_sha256=sha(d.BASE/'accel_deliver.py')))
if __name__=='__main__':main()

"""Audit one explicitly interrupted motor run. Never send signals or write to the signals log."""
from pathlib import Path
import hashlib, json, math, re, struct, sys
from tensorboard.compat.proto.event_pb2 import Event

def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
        return h.hexdigest()

def read_events(path):
    # Check consecutive records, keeping only training totals and the final evaluation.
    total=0
    last_test={}
    tests=[]
    last_train=None
    with path.open('rb') as f:
        while header:=f.read(12):
            assert len(header)==12
            n=struct.unpack('<Q',header[:8])[0]
            data=f.read(n)
            assert len(data)==n and len(f.read(4))==4
            if not (b'Loss/Train_Total' in data or b'Test/' in data or b'Condition/Test_' in data or b'Loss/Val_Total' in data):
                continue
            e=Event.FromString(data)
            for v in e.summary.value:
                if v.tag=='Loss/Train_Total':
                    assert e.step==total and math.isfinite(v.simple_value)
                    total+=1
                    last_train=v.simple_value
                if v.tag=='Test/Max_deg':
                    tests.append(e.step)
                if e.step==46400:
                    last_test[v.tag]=v.simple_value
    return dict(train_events=total,last_zero_step=total-1,last_batch_loss=last_train,
                tests_with_max_deg=len(tests),final_tb_scalars=last_test)

def main(z,out):
    r=z.parent
    job,=r.glob('NA-R2-motor-*')
    q,=r.glob('motor-queue-*')
    src=job/'code/NeuralActuator'
    outputs=src/'outputs'
    event,=outputs.rglob('events.out*')
    doc=json.loads((z/'stop-request.json').read_text())
    assert doc['reason']=='manual_early_termination_by_user' and doc['signal']=='SIGTERM'
    assert doc['last_checkpoint']==46400 and not (job/'produced.sha256').exists()
    assert set(doc['files'])=={'26500-raw','31165-ema','46300-last','46400-last'}
    refs={'26500-raw':r/'R2M-XI-20261211-191052-ksga2nwd/weights',
          '31165-ema':r/'R2M-31165-20261212-095931-VDU83h8l/weights','46400-last':outputs}
    for label,info in doc['files'].items():
        target=z/label/info['file']
        assert not target.is_symlink() and target.stat().st_mode & 0o222==0
        assert sha(target)==info['sha256'] and target.stat().st_size==info['size']
        if label in refs:
            assert sha(refs[label]/target.name)==info['sha256']
    twin,=outputs.glob('logs_motor_condition/run_*/last_params.pkl')
    assert sha(twin)==doc['files']['46400-last']['sha256']
    assert (q/'queue.exit').read_text().strip()=='143'
    end=(job/'train.log').read_bytes()[-50000:].decode(errors='replace')
    assert '46401/100000' in end and 'Terminated' in end and 'EARLY STOPPING' not in end
    block=end.split('[Epoch 46400] Running test set evaluation')[-1]
    assert block.count('° PASS')==4 and '2 tasks still failing' in block
    forces={k:float(x) for k,x in re.findall(r'- (pick_place_\w+) @Full: force=([\d.]+)N',block)}
    assert len(forces)==2
    doc.update(queue_exit=143,queue=q.name,run=job.name,archive=z.name,exit_time=(z/'trainer-exit-time').read_text().strip(),
               original_early_stop=False,full_budget=False,normal_terminal_receipt=False,
               progress_count=46401,force_failures_N_console_3dp=forces,**read_events(event))
    doc['hashes']={name:sha(path) for name,path in {
        'console':job/'train.log','event_file':event,'queue_events':q/'events.tsv','gpu':q/'motor-gpu.csv',
        'process':q/'native-process.tsv','training_yaml':src/'configs/motor_condition.yaml',
        'stop_record':z/'stop-request.json','training_script':src/'train_actuator_diffsim.py'}.items()}
    doc['live_output_pkl_sha256']={str(p.relative_to(outputs)):sha(p) for p in outputs.rglob('*.pkl')}
    with out.open('x') as f:
        json.dump(doc,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
    print(doc['train_events'],doc['tests_with_max_deg'],doc['final_tb_scalars'],doc['force_failures_N_console_3dp'])

if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    main(*(Path(s).resolve() for s in sys.argv[1:]))

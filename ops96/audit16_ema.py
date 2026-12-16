"""Collect the actual winning EMA trials independently from raw best_test. Read only, immutable inputs."""
from audit16_eval import *
from audit16_gates import evaluate
ALL=['W2','S1','W4','P1','P2','P3']
def freeze_ema():
    source_ok()
    cap=read(OUT/'capture.json')['weights']
    assert not (OUT/'selected-ema.json').exists()
    items={}
    for c in ALL:
        m=getread(c);r=ROOT/'runs'/m['run_id'];cfg=yaml.safe_load((SRC/'configs'/(m['job']+'.yaml')).read_text())
        assert cfg['eval_ema_params'] and cap[c+'-last']['run_id']==m['run_id']
        folder,=(ROOT/m['output_path']/('logs_'+m['job'])).glob('run_*')
        ck=folder/'best_test_ema_params.pkl';need=sha(ck)
        tx=(r/'console.log').read_text(errors='replace')
        idx=tx.rindex('/best_test_ema_params.pkl')
        assert 'New BEST TEST EMA' in tx[idx-320:idx]
        epoch=int(re.findall(r'\[Epoch (\d+)\] Running test set evaluation',tx[:idx])[-1])
        tag=c+'-best_ema';copy=DATA/(tag+'.pkl')
        if not copy.exists():shutil.copyfile(ck,copy)
        assert sha(copy)==need==sha(ck)
        obj=pickle.loads(copy.read_bytes())
        entry=dict(cap[c+'-last'],case=tag,file=ck.name,sha256=need,epoch=epoch,role='best_ema',
           params=content(obj['params']),ema_params=content(obj['ema_params']),
           norm=content({k:obj[k] for k in ('feature_mean','feature_std') if k in obj}) if 'feature_mean' in obj else None)
        existing=next((k for k,v in cap.items() if v['sha256']==need and v['code']==c and v['epoch']==epoch and
                 (OUT/'cases'/(k+'-ema_params')/'verified.json').exists()),None)
        items[c]=dict(entry,scored_as=existing or tag)
        print(c,epoch,existing,flush=True)
    write(OUT/'selected-ema.json',items);tab(OUT/'selected-ema.tsv',list(items.values()))
def main():
    if sys.argv[1]=='capture':return freeze_ema()
    for c in sys.argv[1:]:
        item=read(OUT/'selected-ema.json')[c]
        if item['case']==item['scored_as']:score(item['case'],'ema_params',item)
        n=item['scored_as']+'-ema_params'
        v=read(OUT/'cases'/n/'verified.json')
        assert (v['sha256'],v['epoch'],v['ema_params'],v['field'])==(item['sha256'],item['epoch'],item['ema_params'],'ema_params')
        evaluate(n)
        print('VERIFIED',now(),c,n,flush=True)
if __name__=='__main__':main()

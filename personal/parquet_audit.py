"""Compare pinned NAD Parquet objects to the existing CSV rows in published order."""
import collections, concurrent.futures, hashlib, json, os, sys, subprocess
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from release_eval import ROOT, digest, tab, save
REVISION='88838bce278e381a830a71af83e27dfbb1dac414'


def fetch(pair):
    obj,cache=pair
    name=obj['rfilename']
    path=cache/('_'.join(name.split('/')[1:]))
    if not path.exists():
        url=f'https://huggingface.co/datasets/frankzydou/NAD/resolve/{REVISION}/'+name
        subprocess.run(['curl','--fail','--silent','--show-error','--location','--retry','3',
                        '--output',str(path)+'.part',url],check=True)
        assert digest(Path(str(path)+'.part'))==obj['lfs']['sha256']
        Path(str(path)+'.part').rename(path)
    assert path.stat().st_size==obj['size'] and digest(path)==obj['lfs']['sha256']
    return path


def main(run,cache,out):
    meta=json.loads((run.parent/'records/nad-assets.json').read_text())
    assert meta['sha']==REVISION
    hf={x['rfilename']:x for x in meta['siblings']}
    manifest={p:h for h,p in map(str.split,(ROOT/'csv_git_blobs.txt').read_text().splitlines())}
    assert {k:v['blobId'] for k,v in hf.items() if k.endswith('.csv')}==manifest
    cache.mkdir(exist_ok=True,parents=True)
    objects=[v for k,v in sorted(hf.items()) if k.endswith('.parquet')]
    summaries=[]
    checked=[]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        paths=list(pool.map(fetch,[(x,cache) for x in objects]))
    duckdb.execute('SET threads=2')
    for info,f in zip(objects,paths):
        platform,split=f.stem.split('_')
        data=duckdb.read_parquet(str(f)).df()
        keys=[k for k in data.columns if k in ['subset','task','payload','trajectory','trial','payload_g']]
        print(f.name,len(data),keys,data[keys].iloc[0].tolist(),flush=True)
        for ids,ds in data.groupby(keys,sort=False,dropna=False):
            tag=dict(zip(keys,ids))
            if platform=='omx':
                path=f"data/{tag['subset']}/{tag['task']}/{split}/{tag['trajectory']}.csv"
            elif platform=='so101':
                path=f"data/so101/{tag['task']}/{tag['payload']}/{split}/{tag['trajectory']}.csv"
            else:
                path=f"data/franka/lift_hold/{split}/{tag['trajectory']}.csv"
            assert path in manifest,(tag,path)
            csv=pd.read_csv(run/'upstream/NeuralActuator'/path)
            csv.columns=csv.columns.str.strip()
            assert len(csv)==len(ds) and set(csv.columns)==set(data.columns)-set(keys),(path,len(ds),len(csv),set(data.columns)-set(keys)-set(csv.columns))
            a=csv.to_numpy(float)
            b=ds[csv.columns].to_numpy(float)
            bad=~np.isclose(a,b,rtol=1e-12,atol=1e-12,equal_nan=True)
            checked.append(dict(parquet=f.name,csv=path,frames=len(a),columns=a.shape[1],
                           different=int(bad.sum()),max_abs=float(np.nanmax(np.abs(a-b)))))
        summaries.append(dict(parquet=info['rfilename'],sha256=digest(f),rows=len(data),groups=data.groupby(keys).ngroups))
    assert len(checked)==485 and set(r['csv'] for r in checked)==set(manifest)
    tab(out/'packing.tsv',checked)
    save(out/'packing.json',dict(revision=REVISION,duckdb=duckdb.__version__,csv_git_blobs_equal=len(manifest),
         splits=summaries,paths=len(checked),rows=sum(x['frames'] for x in checked),
         numeric_entries=sum(x['frames']*x['columns'] for x in checked),
         different=sum(x['different'] for x in checked),rtol=1e-12,atol=1e-12))
    print('Finished comparison.',flush=True)


if __name__=='__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))

"""Independent R3-R evaluation of exactly three releases. No queue mutation, no training."""
import argparse, csv, json, os, shlex, shutil, subprocess, sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'offline'))
from inventory import REV, blob, git, save, split, tab
from eval_chain import specs
from metrics import analyze, aggregate, digest, gate_stats, weights

EXTRA = {'weight_all': ('omx_weight_all.pkl', 9), 'pick_place': ('omx_pick_place.pkl', 5),
         'so101_extended': ('so101_weight_extended.pkl', 10)}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def main(run, work, report):
    check(__debug__, 'Use a normal interpreter. The existing scoring checks require assertions.')
    src = run/'upstream'/'NeuralActuator'
    check(git(src, 'rev-parse', 'HEAD') == REV and not git(src, 'diff', 'HEAD', '--name-only', '--', '.'), 'source revision')
    check(not work.is_relative_to(run) and not report.is_relative_to(run), 'outputs must be outside the old run')
    check(not report.exists() and not work.exists(), 'require new directories')
    work.mkdir(parents=True)
    report.mkdir(parents=True)
    weights(run, report)
    manifest = {k: h for h, k in map(str.split, (ROOT/'csv_git_blobs.txt').read_text().splitlines())}
    with (ROOT/'reports/phase1/r0/training.tsv').open() as f:
        pinned = {r['job']: r['sha256'] for r in csv.DictReader(f, delimiter='\t')}
    env = {k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','LD_PRELOAD','JAX_PLATFORMS')}
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               XLA_PYTHON_CLIENT_PREALLOCATE='false', CUDA_VISIBLE_DEVICES='0', MUJOCO_GL='egl',
               PYOPENGL_PLATFORM='egl', OPENBLAS_NUM_THREADS='1')
    def redact(s):
        for path, name in [(src,'$SRC'), (run,'$R1'), (work,'$WORK'), (ROOT,'$PROJECT'),
                           (Path(sys.executable).parent.parent,'$ENV'), (Path.home(),'$HOME')]:
            s = s.replace(str(path),name)
        return s
    def call(cmd, local, published):
        start = now()
        with local.open('xb') as stream:
            res = subprocess.run(cmd, cwd=src, env=env, stdout=stream, stderr=subprocess.STDOUT)
        log = redact(local.read_text())
        published.write_text(log)
        meta = dict(start=start, end=now(), argv=[redact(str(x)) for x in cmd], exit=res.returncode,
                    log=published.name, log_sha256=digest(published))
        print(meta, flush=True)
        res.check_returncode()
        return log, meta
    _, gpu = call([sys.executable, '-B', ROOT/'gpu_check.py'], work/'gpu.log', report/'gpu.txt')
    all_rows, all_ids, all_gates, jobs = [], [], [], []
    for group, (name, count) in EXTRA.items():
        dest = work/group
        dest.mkdir()
        _, _, _, script, cfg_path = specs(src, group)
        cfg = yaml.safe_load(cfg_path.read_text())
        check(digest(cfg_path) == pinned[group] and not cfg.get('use_ema_params',False), group)
        train, val, tasks = split(src, cfg)
        check(len(tasks)==count and len(set(tasks.values()))==count, 'task identity')
        for file in train + val + list(tasks.values()):
            check(blob((src/file).read_bytes()) == manifest[file], file)
        model = run/'extra_weights'/name
        hashes = dict(model=name, model_sha256=digest(model), config=cfg_path.name,
                      config_sha256=digest(cfg_path), parameter_key='params', variant='raw')
        result, roll = dest/f'{group}_eval.json', dest/f'{group}_rollouts'
        cmd = [sys.executable, script, '--model_path', model, '--config', cfg_path,
               '--output', result, '--dump_rollout', roll]
        log, meta = call(cmd, dest/'eval.log', report/f'{group}.txt')
        check('Using EMA parameters' not in log and digest(model)==hashes['model_sha256'], 'variant or file drift')
        rows, gates, loads, changes, ids = analyze(src, dest, group, cfg_path, expected=count)
        shutil.copyfile(result, report/result.name)
        for item in ids:
            item.update(csv_sha256=digest(src/item['source']), csv_git_blob=manifest[item['source']], **hashes)
            with np.load(roll/(item['task']+'_rollout.npz'),allow_pickle=False) as d:
                for r in rows:
                    if r['task'] != item['task']:
                        continue
                    n = r['n']
                    label = np.linalg.norm(d['force_gt'][:n],axis=1) > .01
                    probability = d['gate'][:n]
                    r.update(gate_mean=float(probability.mean()), gate_open=int((probability>.5).sum()),
                             **gate_stats(label,probability))
                    check(sum(r[k] for k in ('tp','fp','fn','tn')) == n, 'gate count')
        all_ids.extend(ids)
        all_rows.extend(rows)
        all_gates.extend(gates)
        jobs.append(dict(group=group, **hashes, **meta, steps=sum(x['n'] for x in ids), tasks=len(ids),
                         windows=len(rows), inputs=[cfg['history_length']+1,cfg['feature_dim']],
                         script_sha256=digest(src/script), data_dt=cfg['data_dt'],
                         outputs='effort, gated XYZ, raw XYZ, gate, condition', result_sha256=digest(result)))
        if loads:
            tab(report/'payload.tsv',loads)
            tab(report/'events.tsv',changes)
    check(len(all_ids)==len({(x['group'],x['task']) for x in all_ids})==24, 'R3-R group/task')
    for name, data in [('artifacts',all_ids), ('windows',all_rows), ('tasks',[r for r in all_rows if r['window']=='full']),
                       ('gate',all_gates), ('means',aggregate(all_rows))]:
        tab(report/(name+'.tsv'),data)
    save(report/'run.json',dict(revision=REV, gpu=gpu, jobs=jobs, tasks=len(all_ids), windows=len(all_rows),
                                steps=sum(x['n'] for x in all_ids), scoring_sha256=digest(ROOT/'offline/metrics.py')))
    print('Scored',len(all_rows),'windows',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ['run','work','report']:
        parser.add_argument(arg,type=lambda x:Path(x).resolve())
    main(**vars(parser.parse_args()))

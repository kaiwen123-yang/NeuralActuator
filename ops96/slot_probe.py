"""Single-process CUDA qualification for vacant slots. No formal training credit.

Run in a fresh diagnostic directory populated by preflight.link_inputs.
The caller supplies an isolated cache and any already verified parent checkpoint.
"""
from importlib import import_module
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import yaml
from common import JOBS, PARENTS, PUBLIC, ROOT, SRC, STATE, now, read, sha, source_ok, write

# Batch, seed, curriculum boundaries and actual window lengths at the fixed commit.
SPECS = {
    'W4': (12, 0, [2000, 5000], [128, 192, 256]),
    'O1': (16, 1, [6000, 12000], [128, 256, 320]),
    'X1': (16, 0, [6000, 12000], [128, 256, 320]),
    'X2': (16, 3, [6000, 12000], [128, 256, 320]),
}


def inputs(code, dest):
    assert sys.flags.optimize == 0
    assert dest.is_relative_to(ROOT) and dest != ROOT
    assert not any(dest.is_relative_to(d) for d in (ROOT/'runs', SRC.parent, STATE, PUBLIC))
    for name in ('diagnostic-logs', 'diagnostic-outputs', 'events.jsonl', 'phase', 'phase.tmp',
                 'passed.json', 'updates.json'):
        assert not os.path.lexists(dest/name), name
    assert not any(k.startswith('CUDA_MPS_') for k in os.environ)
    assert os.environ['JAX_PLATFORMS'] == 'cuda'
    assert os.environ['JAX_COMPILATION_CACHE_DIR']
    source_ok()
    item = read(PUBLIC/'r0/jobs.json')[code]
    job = JOBS[code][0]
    module = 'train_actuator_diffsim' + ('' if code == 'W4' else '_so101')
    config = Path('configs', job+'.yaml')
    script = Path('scripts', 'train_'+job+'.sh')
    assert item['job'] == job and item['parent'] == PARENTS.get(code)
    assert sha(config) == item['config_sha256'] and sha(script) == item['script_sha256']
    assert sha(module+'.py') == item['source_sha256']
    cfg = yaml.safe_load(config.read_text())
    assert sha(cfg['mjcf_path']) == item['dynamics_sha256']
    windows = cfg['curriculum_steps'] + [cfg['rollout_steps']]
    assert (cfg['batch_size'], cfg['seed'], cfg['curriculum_epochs'], windows) == SPECS[code]
    assert cfg['ema_decay'] > 0 and cfg['seed'] == item['seed']
    last = cfg['curriculum_epochs'][-1]
    assert last % cfg['val_interval'] == last % cfg['eval_interval'] == 0
    parent_hash = None
    if item['parent']:
        parent = item['parent']
        name = JOBS[parent][0]+'_params_best_test.pkl'
        assert cfg['resume_from'] == 'outputs/'+name
        m = read(STATE/'jobs'/(parent+'.json'))
        assert m['code'] == parent and m['training_verified'] and m['training_exit_code'] == 0
        assert m['selection_rule'] == 'best_test' and m['checkpoint_file'] == 'code/NeuralActuator/outputs/'+name
        assert m['checkpoint_sha256'] and sha(cfg['resume_from']) == m['checkpoint_sha256']
        parent_hash = m['checkpoint_sha256']
    else:
        assert not cfg.get('resume_from')
    return module, config, cfg, windows, dict(job=job, code=code, seed=cfg['seed'],
        config_sha256=item['config_sha256'], parent_checkpoint_sha256=parent_hash)


def probe(code):
    dest = Path.cwd()
    module, config, cfg, windows, identity = inputs(code, dest)
    import jax
    jax.config.update('jax_compilation_cache_dir', os.environ['JAX_COMPILATION_CACHE_DIR'])
    sys.path.insert(0, str(dest))
    trainer = import_module(module)
    assert Path(trainer.__file__).resolve() == (SRC/(module+'.py')).resolve()
    device, = jax.devices()
    assert jax.default_backend() == device.platform == 'gpu'
    results = []
    writers = []
    writer_cls = trainer.SummaryWriter

    def writer(*args, **kwargs):
        w = writer_cls(*args, **kwargs)
        writers.append(w)
        return w

    def log(event, **values):
        with (dest/'events.jsonl').open('a') as f:
            print(json.dumps(dict(at=now(), pid=os.getpid(), event=event, **values), allow_nan=False), file=f)

    class Finished(Exception):
        pass

    class Windows:
        def __init__(self, it, *args, **kwargs):
            assert len(it) == cfg['epochs'] and kwargs['desc'] == 'Training'
            txt = next((dest/'diagnostic-logs').glob('run_*/log.txt')).read_text(errors='replace')
            assert 'Random seed: '+str(cfg['seed']) in txt
            if cfg.get('resume_from'):
                from relay_policy import check_load_text
                check_load_text(txt, code, cfg)
                assert 'Adopted feature normalization stats from checkpoint' in txt

        def set_postfix(self, *args, **kwargs):
            pass

        def __iter__(self):
            for h, start in zip(windows, [0]+cfg['curriculum_epochs']):
                tmp = dest/'phase.tmp'
                tmp.write_text(str(h))
                tmp.replace(dest/'phase')
                log('enter', window=h, diagnostic_index=start)
                begin = len(results)
                for epoch in range(start, min(start+225, cfg['epochs'])):
                    # Exercise the original validation and test at the final boundary.
                    if epoch % cfg['val_interval'] == 0 and epoch != cfg['curriculum_epochs'][-1]:
                        continue
                    before = len(results)
                    yield epoch
                    assert len(results) == before+1 and results[-1]['window'] == h
                    if sum(r['accepted'] for r in results[begin:]) == 2:
                        break
                    assert results[-1]['notfinite_count'] < 200, 'consecutive rejected gradients'
                assert sum(r['accepted'] for r in results[begin:]) == 2
                ema = trainer._EMA_PARAMS
                jax.block_until_ready(ema)
                assert ema is not None and all(v.device == device for v in jax.tree.leaves(ema))
                assert all(np.isfinite(v).all() for v in jax.tree.leaves(jax.device_get(ema)))
                log('complete', window=h, attempts=len(results)-begin, accepted=2, ema_finite=True)
            raise Finished

    class JaxProxy:
        def __getattr__(self, name):
            return getattr(jax, name)

        def jit(self, fn, *args, **kwargs):
            original = jax.jit(fn, *args, **kwargs)
            if fn.__name__ != 'train_step':
                return original
            compiled = {}

            def update(*values):
                state = values[0]
                b, h = values[4].shape[:2]
                assert jax.config.jax_enable_x64
                assert b == cfg['batch_size'] and h == int((dest/'phase').read_text())
                jax.block_until_ready(values)
                row = dict(window=h, batch=b, repeat=1+sum(r['window'] == h for r in results),
                           step_before=int(state.step), backend='gpu', x64=True)
                if h not in compiled:
                    t0 = time.perf_counter()
                    lowered = original.lower(*values)
                    t1 = time.perf_counter()
                    compiled[h] = lowered.compile()
                    t2 = time.perf_counter()
                    stats = compiled[h].memory_analysis()
                    assert stats and stats.temp_size_in_bytes > 0
                    row.update(lower_s=t1-t0, xla_compile_s=t2-t1, xla_temp_bytes=int(stats.temp_size_in_bytes))
                    log('compiled', **row)
                t0 = time.perf_counter()
                out = compiled[h](*values)
                jax.block_until_ready(out)
                elapsed = time.perf_counter()-t0
                new, loss, aux = out
                # Initial parent tensors can be NumPy. Verify the actual result device.
                assert loss.device == device and all(v.device == device for v in jax.tree.leaves(new.params))
                params, opt, obj, metrics = jax.device_get((new.params, new.opt_state, loss, aux))
                leaves = jax.tree.leaves((params, opt, obj, metrics))
                finite = all(np.isfinite(v).all() for v in leaves)
                old = jax.tree.leaves(jax.device_get(state.params))
                delta = max(float(np.max(np.abs(a-b))) for a, b in zip(old, jax.tree.leaves(params), strict=True))
                grad = bool(opt.last_finite) if hasattr(opt, 'last_finite') else None
                row.update(step_after=int(new.step), update_s=elapsed, loss=float(obj) if np.isfinite(obj) else None,
                    max_param_delta=delta if np.isfinite(delta) else None, grad_finite=grad, finite=finite,
                    accepted=bool(finite and np.isfinite(delta) and delta > 0 and grad is not False),
                    notfinite_count=int(getattr(opt, 'notfinite_count', 0)),
                    total_notfinite=int(getattr(opt, 'total_notfinite', 0)),
                    peak_allocator_bytes=device.memory_stats().get('peak_bytes_in_use'),
                    rss_high_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    nan_in_outputs=any(np.isnan(v).any() for v in leaves))
                results.append(row)
                log('synchronized', **row)
                write(dest/'updates.json', results)
                assert finite and np.isfinite(delta) and row['step_after'] == row['step_before']+1
                assert grad is not False or delta == 0
                return out
            return update

    log('gpu', gpu=device.device_kind, **identity)
    trainer.tqdm, trainer.jax, trainer.SummaryWriter = Windows, JaxProxy(), writer
    (dest/'diagnostic-outputs').mkdir()
    # None of these four upstream scripts provides --seed. The YAML selects it.
    sys.argv = [trainer.__file__, '--train_config', str(config), '--log_dir', 'diagnostic-logs',
                '--model_out', 'diagnostic-outputs/params.pkl']
    try:
        trainer.main()
    except Finished:
        pass
    else:
        raise RuntimeError('Diagnostic did not complete its window sequence')
    finally:
        for w in writers:
            w.close()
    from history import events
    assert len(writers) == 1
    test_epoch = cfg['curriculum_epochs'][-1]
    scores = events(dest/'diagnostic-logs')[test_epoch]
    tags = ['Loss/Val_Total', 'Test/Max_deg']
    if cfg.get('eval_ema_params'):
        tags.append('Test/Max_deg_ema')
    assert all(np.isfinite(scores[k]) for k in tags)
    assert [v['window'] for v in results if v['accepted']] == [h for h in windows for _ in range(2)]
    assert [v['step_after'] for v in results] == list(range(1, len(results)+1))
    assert sha(config) == identity['config_sha256']
    if cfg.get('resume_from'):
        assert sha(cfg['resume_from']) == identity['parent_checkpoint_sha256']
    jax.effects_barrier()
    log('passed', windows=windows, updates=len(results))
    write(dest/'passed.json', dict(at=now(), process=os.getpid(), **identity, windows=windows,
          updates=results, diagnostic_only=True, test_epoch=test_epoch, metrics={k:scores[k] for k in tags}))


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in SPECS or sys.flags.optimize:
        raise SystemExit('Usage: python -B slot_probe.py W4|O1|X1|X2 (assertions required)')
    probe(sys.argv[1])

"""CPU-only matched comparisons. No model selection, training or evaluation writes."""
import hashlib
import math
import re
from pathlib import Path
from common import KIT, ROOT, PUBLIC, STATE, read, sha, tab, tsv, JOBS

_RELEASE = {
    'weight_all': 'omx_weight_all_ema.pkl', 'force_sensor': 'omx_force_sensor.pkl',
    'no_load_no_gripper': 'omx_no_load_no_gripper.pkl',
    'no_load_with_gripper': 'omx_no_load_with_gripper.pkl',
    'franka_lift_hold': 'franka_lift_hold.pkl', 'so101_weight': 'so101_weight.pkl'
}
_NA = {'', 'NA', None}
_WINDOWS = ('100', '300', '500', '600', 'full')
_META = {'group', 'task', 'window', 'n', 'source'}


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _release_hash(group):
    name = _RELEASE[group]
    matches = [h for h, n in (line.split() for line in (KIT/'weights.sha256').read_text().splitlines()) if n == name]
    _check(len(matches) == 1, 'unverified release')
    return matches[0]


def _table(directory, group, combined=False):
    path = directory/'tasks.tsv'
    digest = sha(path)
    rows = {}
    for r in tsv(path):
        if combined and r['group'] != group:
            continue
        key = r['task'], r['window']
        _check(r['group'] == group and r['task'] and key not in rows, 'mixed or duplicate rollout row')
        _check(r['source'] in ('official', 'NPZ-only') and r['window'] in _WINDOWS, 'unexpected provenance')
        n = int(r['n'])
        _check(n > 0 and (r['window'] == 'full' or n == int(r['window'])), 'invalid rollout horizon')
        for metric in set(r) - _META:
            if r[metric] not in _NA:
                _check(math.isfinite(float(r[metric])), 'nonfinite '+metric)
        rows[key] = r
    _check(digest == sha(path), 'tasks changed during read')
    artifacts = {v['task']: v for v in tsv(directory/'artifacts.tsv') if v['group'] == group}
    return rows, digest, artifacts


def _verified(code, variant, directory, jobs):
    job = JOBS[code][0]
    group = job.split('_ft')[0]
    base, = [v for v in jobs.values() if v['job'] == group]
    result_path = directory/'result.json'
    result_digest = sha(result_path)
    report = read(result_path)
    release = variant == 'release'
    stage = 'R1' if release else 'R2'
    _check((report['job'], report['group'], report['stage'], report['variant']) ==
           (job, group, stage, variant), 'evaluation identity mismatch')
    _check(report['evaluation_exit_code'] == 0 and report['mode'] == 'MJX rollout', 'unverified evaluation')
    ck = report['checkpoint_sha256']
    _check(re.fullmatch('[a-f0-9]{64}', ck) and report['base_eval_config_sha256'] == base['config_sha256'],
           'invalid checkpoint or base config')
    expected = base['config_sha256']
    if release:
        _check(ck == _release_hash(group), 'wrong release checkpoint')
    else:
        m = read(STATE/'jobs'/(code+'.json'))
        _check(m['training_verified'] and m['training_exit_code'] == 0 and m['selection_rule'] == 'best_test',
               'incomplete training')
        _check(m['code'] == code and m['checkpoint_sha256'] == ck and
               all(m[k] == jobs[code][k] for k in ('job', 'parent', 'upstream_commit', 'config_sha256', 'dataset_sha256')),
               'job provenance mismatch')
        if m['parent']:
            parent = read(STATE/'jobs'/(m['parent']+'.json'))
            if code in ('W2','W4') and m['parent']=='W1' and parent['training_exit_code']==143:
                from w1_parent import released
                parent=released(code,jobs)
                _check(m.get('parent_review_sha256')==parent['parent_review_sha256'],'wrong independent parent review')
            else:
                _check(parent['training_verified'],'unverified parent')
            _check(m['parent_checkpoint_sha256'] == parent['checkpoint_sha256']
                   and m['parent_run_id'] == parent['run_id'], 'wrong parent')
        if variant == 'ema':
            cfg = ROOT/m['training_path']/'configs'/(group+'.yaml')
            _check(sha(cfg) == expected, 'EMA base config mismatch')
            expected = hashlib.sha256((cfg.read_text().rstrip()+'\nuse_ema_params: true\n').encode()).hexdigest()
    _check(report['eval_config_sha256'] == expected, 'wrong evaluation config')
    rows, digest, artifacts = _table(directory, group)
    full = {t: int(r['n']) for (t,w),r in rows.items() if w == 'full'}
    _check(len(rows) == report['windows'] and len(full) == report['n_tasks'] == base['test'] and
           sum(full.values()) == report['n_steps'] and full == {k:int(a['n']) for k,a in artifacts.items()},
           'rollout count mismatch')
    _check(set(rows) == {(t,w) for t,n in full.items() for w in _WINDOWS if w == 'full' or n >= int(w)},
           'missing applicable windows')
    _check(sha(result_path) == result_digest, 'result changed during read')
    return rows, artifacts, dict(checkpoint_sha256=ck, tasks_sha256=digest, result_sha256=result_digest)


def _dev2(group):
    directory = KIT/'reports/dev2/r1'
    if group not in _RELEASE or not (directory/'tasks.tsv').is_file():
        return None
    rows, digest, artifacts = _table(directory, group, combined=True)
    if not rows:
        return None
    ck = _release_hash(group)
    _check(any(row['file'] == _RELEASE[group] and row['sha256'] == ck and row['matches_release'] == 'True'
               for row in tsv(directory/'weights.tsv')), 'dev2 release digest mismatch')
    return rows, artifacts, dict(checkpoint_sha256=ck, tasks_sha256=digest)


def _prior(code, variant, jobs, public):
    directory = public/'r2'/code/variant
    if not (directory/'result.json').is_file() and code == 'W1':
        replay = public/'parallel/backfill-20261212'
        receipt = replay/'W1-replay.json'
        if receipt.is_file():
            directory = replay/'W1'/variant
            _check(read(receipt)[variant] == sha(directory/'result.json'), 'replay digest mismatch')
    if (directory/'result.json').is_file():
        return _verified(code, variant, directory, jobs)
    return None


def build(code, variant, source, dest):
    """Write new comparison, coverage and missing tables. Deltas are source minus reference."""
    source, dest = Path(source), Path(dest)
    _check(code in JOBS and variant in ('release', 'raw', 'ema'), 'unknown identity')
    _check(not dest.exists() or (dest.is_dir() and not any(dest.iterdir())), 'destination not empty')
    # A published R1 snapshot can also be verified on the publisher PC.
    public = source.parents[1] if variant == 'release' and source.parent.name == 'r1' else PUBLIC
    jobs = read(public/'r0/jobs.json')
    group = JOBS[code][0].split('_ft')[0]
    current, artifacts, provenance = _verified(code, variant, source, jobs)
    refs = [('dev2_R1', 'release', _dev2(group), 'missing_release_group')]
    if variant != 'release':
        r1 = public/'r1'/group
        baseline = None
        if (r1/'result.json').is_file() and group in _RELEASE:
            base_code, = [k for k,item in JOBS.items() if item[0] == group]
            baseline = _verified(base_code, 'release', r1, jobs)
        refs.append(('D54_R1', 'release', baseline, 'missing_release_group'))
        parent = jobs[code]['parent']
        if parent:
            same = JOBS[parent][0].split('_ft')[0] == group
            refs.append(('D54_parent_'+parent, variant, _prior(parent, variant, jobs, public) if same else None,
                         'missing_parent_evaluation' if same else 'different_evaluation_group'))
        if code == 'W4':
            refs.append(('D54_peer_F1', variant, _prior('F1', variant, jobs, public), 'missing_peer_evaluation'))
    cells, gaps, coverage = [], [], []
    for label, ref_variant, ref, absent in refs:
        meta = dict(code=code, variant=variant, group=group, reference=label, reference_variant=ref_variant)
        old, origins, evidence = ref or ({}, {}, {})
        start_cells, start_gaps = len(cells), len(gaps)
        matched = 0
        for task, w in sorted(set(current) | set(old)):
            a, b = current.get((task,w)), old.get((task,w))
            key = dict(**meta, task=task, window=w)
            reason = None
            if ref is None:
                reason = absent
            elif not a or not b:
                reason = 'missing_source_window' if not a else 'missing_reference_window'
            elif task not in origins or artifacts[task]['source'] != origins[task]['source']:
                reason = 'different_or_missing_csv'
            elif int(a['n']) != int(b['n']) or int(artifacts[task]['n']) != int(origins[task]['n']):
                reason = 'different_length'
            if reason:
                gaps.append(dict(**key, metric=None, reason=reason))
                continue
            matched += 1
            for metric in sorted((set(a) | set(b)) - _META):
                x, y = a.get(metric), b.get(metric)
                if x in _NA and y in _NA:
                    continue
                if x in _NA or y in _NA:
                    gaps.append(dict(**key, metric=metric, reason='source_NA' if x in _NA else 'reference_NA'))
                    continue
                cells.append(dict(**key, n=a['n'], source_kind=a['source'], reference_kind=b['source'],
                                  metric=metric, value=float(x), reference_value=float(y), delta=float(x)-float(y)))
        coverage.append(dict(**meta, source_windows=len(current), reference_windows=len(old), matched_windows=matched,
                             cells=len(cells)-start_cells, gaps=len(gaps)-start_gaps, **evidence))
    dest.mkdir(exist_ok=True, parents=True)
    for filename, rows, header in [('comparison', cells, 'code variant group reference reference_variant task window n source_kind reference_kind metric value reference_value delta'),
                                   ('missing', gaps, 'code variant group reference reference_variant task window metric reason'),
                                   ('coverage', coverage, '')]:
        path = dest/(filename+'.tsv')
        if rows:
            tab(path,rows)
        else:
            path.write_text('\t'.join(header.split())+'\n', encoding='utf-8')
    return dict(code=code, variant=variant, windows=len(current), cells=len(cells), gaps=len(gaps),
                matched_windows={r['reference']:r['matched_windows'] for r in coverage}, **provenance)

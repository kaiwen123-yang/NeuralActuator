"""CPU-only summaries from an immutable copy of history.snapshot's test_detail.tsv.

All values are in the logged units. Fixed test windows do not stand for full
rollouts. No checkpoint is selected here, and no formal result is written.
"""
from common import *
from bisect import bisect_right
from statistics import fmean
import math
import re


def _number(value):
    if value in (None, '', 'NA'):
        return None
    x = float(value)
    return x if math.isfinite(x) else None


def _trend(samples, tag, cadence):
    """Compare disjoint blocks of five tests inside a single curriculum stage."""
    epochs = [e for e, _ in samples]
    values = [_number(row.get(tag)) for _, row in samples]
    valid = [v for v in values if v is not None]

    def block(n):
        part = values[-n:][:5]
        steps = epochs[-n:][:5]
        if len(values) < n or None in part or steps[-1] - steps[0] != cadence * 4:
            return None
        return fmean(part)

    previous, recent = block(10), block(5)
    delta = None
    if previous is not None and recent is not None and epochs[-5] - epochs[-6] == cadence:
        delta = recent - previous
    return dict(first_test=epochs[0], last_test=epochs[-1], tests=len(values),
                valid=len(valid), first_value=values[0], last_value=values[-1],
                observed_mean=fmean(valid) if valid else None,
                previous5_mean=previous, last5_mean=recent, last5_minus_previous5=delta)


def _save(dest, name, rows):
    if not rows:
        return
    file = dest / name
    if file.exists():
        raise FileExistsError(file)
    tab(file, rows)
    if file.stat().st_size > 4 * 1024 * 1024:
        raise ValueError('unexpectedly large summary: ' + name)


def build(code, manifest, detail, dest):
    """Summarize one run; caller supplies an immutable input and empty output dir."""
    detail, dest = Path(detail), Path(dest)
    if (manifest['code'] != code or manifest['job'] != JOBS[code][0]
            or not manifest['run_id'].startswith(code + '-' + manifest['job'] + '-')):
        raise ValueError('run identity mismatch')
    item = read(PUBLIC / 'r0/jobs.json')[code]
    if (manifest['config_sha256'] != item['config_sha256']
            or manifest['dataset_sha256'] != item['dataset_sha256']
            or manifest['upstream_commit'] != REV):
        raise ValueError('configuration or source mismatch')
    cfg = item['settings']
    limits = cfg.get('curriculum_epochs', [])
    horizons = cfg.get('curriculum_steps', []) + [cfg['rollout_steps']]
    cadence = cfg['eval_interval']
    if len(horizons) != len(limits) + 1 or cadence < 1:
        raise ValueError('unexpected original curriculum')
    with detail.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or not {'epoch', 'window', 'Test/Max_deg'} <= set(columns):
            raise ValueError('invalid test snapshot header')
        rows = list(reader)
    if not rows:
        raise ValueError('empty test snapshot')
    phases = {}
    prev = -1
    for row in rows:
        if None in row or None in row.values():
            raise ValueError('incomplete test snapshot row')
        epoch = int(row['epoch'])
        phase = bisect_right(limits, epoch)
        if epoch <= prev or epoch % cadence or int(row['window']) != horizons[phase]:
            raise ValueError('test order, cadence or training horizon mismatch')
        phases.setdefault(phase, []).append((epoch, row))
        prev = epoch

    # Keep the logged metric names, in particular SO-101 jaw angles versus
    # the gripper metrics of other robots. Never infer units from 'Grip'.
    task_tags = {}
    aggregate = []
    ignored = 0
    for key in columns:
        if key.startswith(('Test/', 'Test_Window/')):
            aggregate.append(key)
        elif key.startswith('Test_Task/'):
            m = re.fullmatch(r'Test_Task/(.+)/([^/@]+)@(\d+|[Ff][Uu][Ll][Ll])', key)
            if not m:
                ignored += 1
                continue
            task, metric, window = m.groups()
            task_tags.setdefault((task, window), {})[metric] = key

    def order(pair):
        task, window = pair
        return task, int(window) if window.isdigit() else math.inf

    pairs = sorted(task_tags, key=order)
    info = dict(code=code, run_id=manifest['run_id'])
    ending = next(reversed(phases))
    last_epoch, last = phases[ending][-1]
    latest = []
    trends = []
    stages = []
    for index, samples in phases.items():
        stage = dict(**info, stage=index + 1, train_steps=horizons[index])
        for tag in aggregate:
            stages.append(dict(**stage, tag=tag, **_trend(samples, tag, cadence)))
        for task, window in pairs:
            tags = task_tags[task, window]
            line = dict(**stage, task=task, test_window=window)
            if index == ending:
                r = dict(**line, epoch=last_epoch)
                for metric, tag in tags.items():
                    if metric in r:
                        raise ValueError('reserved column name')
                    r[metric] = last[tag] if _number(last[tag]) is not None else None
                latest.append(r)
            for metric, tag in tags.items():
                trends.append(dict(**line, metric=metric, **_trend(samples, tag, cadence)))

    _save(dest, 'latest_tasks.tsv', latest)
    _save(dest, 'task_trends.tsv', trends)
    _save(dest, 'stage_trends.tsv', stages)
    used = aggregate + [key for tags in task_tags.values() for key in tags.values()]
    bad = sum(row[key] not in ('', 'NA') and _number(row[key]) is None
              for row in rows for key in used)
    return dict(**info, kind='training_test_diagnostics', tests=len(rows), last_epoch=last_epoch,
                stages_observed=len(phases), training_window=horizons[ending],
                tasks_logged=len({task for task, _ in pairs}), expected_tasks=item['test'],
                latest_pairs=len(latest), task_stage_rows=len(trends), aggregate_stage_rows=len(stages),
                missing_latest_values=sum(_number(last[k]) is None for k in used),
                nonfinite_values=bad, unparsed_task_tags=ignored,
                missing_intervals=(last_epoch - int(rows[0]['epoch'])) // cadence + 1 - len(rows),
                snapshot_sha256=sha(detail))

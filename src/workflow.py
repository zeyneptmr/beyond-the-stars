"""Small persistent notebook orchestration helpers; no experiment runs on import."""
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from .data import ROOT, private, read_main, make_windows, file_digest, save_json, require


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def cached_main(cfg):
    """Reuse the validated dataframe after reconnection, with file/code identity checks."""
    folder = private(cfg)/'workflow'
    folder.mkdir(parents=True, exist_ok=True)
    signature = fingerprint({'file': file_digest(private(cfg)/cfg['main_csv']),
                             'separator': cfg['main_separator'], 'code': file_digest(ROOT/'src/data.py')})
    record, cache = folder/'main.json', folder/'main.joblib'
    if record.exists():
        require(json.loads(record.read_text())['signature'] == signature,
                'Main file/parser changed; review a new run instead of mixing cached frames.')
        require(cache.exists(), 'Validated main cache is missing.')
        return joblib.load(cache)
    frame = read_main(cfg)
    joblib.dump(frame, cache.with_suffix('.tmp')); cache.with_suffix('.tmp').replace(cache)
    save_json(record, {'signature': signature, 'rows': len(frame)})
    return frame


def cached_windows(df, cfg, smoke=False):
    folder = private(cfg)/'workflow'
    folder.mkdir(parents=True, exist_ok=True)
    signature = fingerprint({'frame': hashlib.sha256(pd.util.hash_pandas_object(df[['product_id', 'date', 'point']], index=True).to_numpy().tobytes()).hexdigest(),
                             'config': {k: cfg[k] for k in ['coverage_mode', 'coverage_csv', 'history_days',
                             'horizon_days', 'stride_days', 'min_history', 'min_future', 'anchor_start',
                             'split_periods', 'min_windows_per_split', 'min_products_per_split', 'smoke']},
                             'accepted': cfg['reviews']['retrospective_availability_limit_accepted'],
                             'coverage_digest': file_digest(private(cfg)/cfg['coverage_csv']) if cfg['coverage_mode']=='documented' else None,
                             'code': file_digest(ROOT/'src/data.py'), 'smoke': smoke})
    key = 'windows_smoke' if smoke else 'windows_full'
    record, cache = folder/f'{key}.json', folder/f'{key}.joblib'
    if record.exists() and json.loads(record.read_text())['signature'] == signature:
        require(cache.exists(), 'Window cache missing; inspect workflow state.')
        return joblib.load(cache)
    windows = make_windows(df, cfg, smoke=smoke)
    joblib.dump(windows, cache.with_suffix('.tmp')); cache.with_suffix('.tmp').replace(cache)
    save_json(record, {'signature': signature, 'rows': len(windows)})
    return windows


def cached_report(cfg, stage, signature, output_paths, action, allow=False):
    """Skip only completed, matching outputs. Gates never grant approval themselves."""
    record = private(cfg)/f'workflow/{stage}.json'
    paths = [Path(p) for p in output_paths]
    if record.exists():
        previous = json.loads(record.read_text())
        require(previous['signature'] == signature, f'{stage} inputs changed; review instead of overwriting.')
        require(all(p.exists() and file_digest(p) == previous['outputs'].get(str(p)) for p in paths),
                f'{stage} completed outputs changed or missing.')
        return {'status': 'reused', 'outputs': [str(p) for p in paths]}
    require(allow, f'Explicit notebook approval required for {stage}.')
    result = action()
    require(all(p.exists() for p in paths), f'{stage} did not produce expected outputs.')
    save_json(record, {'signature': signature, 'outputs': {str(p): file_digest(p) for p in paths}})
    return result

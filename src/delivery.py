"""Read-only archive checks and safe public summaries for the final notebook.

No model or dataset is loaded at import. The compatibility registry names exact
historical/current source digests; it never alters a historical receipt.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compatible_digest(module, recorded):
    current = digest(ROOT/f'src/{module}.py')
    if recorded == current:
        return True
    registry = json.loads((ROOT/'docs/source_compatibility.json').read_text())
    entry = registry['modules'].get(module, {})
    return (recorded == entry.get('historical_sha256')
            and current == entry.get('delivery_sha256'))


def validate_archive(cfg, df, windows):
    """Check frozen identities without creating, repairing or rewriting artifacts."""
    import copy
    import numpy as np
    import pandas as pd
    from .data import private, require
    root = private(cfg)
    folder = root/'forecast'
    run = json.loads((folder/'run_manifest.json').read_text())
    config = copy.deepcopy(cfg)
    config['sentiment'].pop('inference_batch_size', None)
    require(run['inputs']['config'] == config and not run['inputs']['smoke'], 'Archive config mismatch.')
    require(all(compatible_digest(k, v) for k, v in run['inputs']['code'].items()), 'Unknown archive source change.')
    require(run['inputs']['frame'] == hashlib.sha256(pd.util.hash_pandas_object(
        df[['product_id', 'date', 'point', 'text_id']], index=True).to_numpy().tobytes()).hexdigest(), 'Archive frame mismatch.')
    require(run['inputs']['windows'] == hashlib.sha256(windows.drop(columns='history_ids').to_json(
        date_format='iso').encode()).hexdigest(), 'Archive windows mismatch.')
    require(run['inputs']['threshold'] == digest(root/'sentiment/thresholds_bert.json'), 'Threshold mismatch.')
    meta = json.loads((root/'sentiment/cache_bert_manifest.json').read_text())
    require(run['inputs']['sentiment'] == meta['fingerprint'], 'Sentiment fingerprint mismatch.')
    scope = json.loads((folder/'reduced_robustness_protocol.json').read_text())
    require(scope['status'] == 'completed' and scope['run_signature'] == run['signature'], 'Incomplete reduced protocol.')
    require(scope['selected_stress_combinations'] == 3 and scope['seeds_for_stress'] == [13], 'Stress scope mismatch.')
    for name, value in scope['output_sha256'].items():
        require(digest(folder/name) == value, f'Changed archived output: {name}')
    for name, value in scope['selected_part_sha256'].items():
        require(digest(folder/'parts'/name) == value, f'Changed archived part: {name}')
    predictions = pd.read_csv(folder/'predictions.csv', dtype={'window_id': str, 'product_id': str})
    truth = windows[windows.primary & windows['split'].eq('test')].copy()
    truth.index = truth.index.astype(str)
    require(not predictions.duplicated(['model', 'seed', 'scenario', 'window_id']).any(), 'Duplicate archive predictions.')
    require(np.isfinite(predictions.prediction).all() and predictions.prediction.between(0, 1).all(), 'Invalid prediction.')
    for _, group in predictions.groupby(['model', 'seed', 'scenario']):
        require(set(group.window_id) == set(truth.index), 'Incomplete archive windows.')
        aligned = truth.loc[group.window_id]
        require(np.allclose(group.target, aligned.target, rtol=0, atol=1e-12)
                and np.array_equal(group.product_id.astype(str), aligned.product_id.astype(str))
                and np.array_equal(pd.to_datetime(group.t), pd.to_datetime(aligned.t))
                and np.array_equal(group.future_n, aligned.future_n), 'Archive alignment mismatch.')
    require(set(predictions.scenario) == {'clean', 'missing_text_0.25', 'missing_numeric_1.0', 'missing_text_1.0'}, 'Unexpected scenarios.')
    clean = predictions[predictions.scenario.eq('clean')]
    learned = clean[~clean.model.isin(['B0', 'B1', 'Hybrid_fixed'])]
    require(learned[['model', 'seed']].drop_duplicates().shape[0] == 27, 'Expected 27 clean learned runs.')
    return {'run': run, 'scope': scope, 'predictions': predictions,
            'metrics': pd.read_csv(folder/'metrics.csv')}


def public_summary(frame):
    """Remove direct identifiers/text; anonymize product keys consistently per frame."""
    result = frame.copy()
    forbidden = [c for c in result if any(s in c.lower() for s in
                 ['comment', 'text_id', 'annotation_id', 'normalized_id', 'url', 'user', 'seller', 'notes'])
                 or c.lower() in ['text', 'history_ids']]
    result = result.drop(columns=forbidden)
    product_columns = [c for c in result if c == 'product_id' or c.endswith('_product')]
    values = sorted({str(v) for c in product_columns for v in result[c].dropna()})
    labels = {v: f'Product {i+1:03d}' for i, v in enumerate(values)}
    for column in product_columns:
        result[column] = result[column].map(lambda v: labels.get(str(v), v))
    return result


_DEMO_CACHE = {}


def fast_demo(cfg, df, windows):
    """Replay two archived cases, then run the frozen small head on cached inputs.

    No BERT inference, feature fitting, or all-product feature transformation.
    The second case is selected for explanation only, never for model selection.
    """
    import time
    import joblib
    import numpy as np
    import pandas as pd
    import torch
    from .data import private, require
    from .models import Fusion, predict
    from .evaluate import variant_arrays
    started = time.perf_counter()
    checked = validate_archive(cfg, df, windows)
    root = private(cfg)
    folder = root/'forecast'
    frame = checked['predictions']
    clean = frame[frame.model.eq('G') & frame.seed.eq(13) & frame.scenario.eq('clean')]
    missing = frame[frame.model.eq('G') & frame.seed.eq(13) & frame.scenario.eq('missing_numeric_1.0')]
    test = windows[windows.primary & windows['split'].eq('test')].sort_values(['t', 'product_id'])
    wrong = clean[(clean.target >= cfg['risk_threshold']) != (clean.prediction >= cfg['risk_threshold'])]
    failures = (wrong if len(wrong) else clean).copy()
    failures['error'] = np.abs(failures.target-failures.prediction)
    failure = failures.sort_values(['error', 'window_id'], ascending=[False, True]).iloc[0].window_id
    examples = [('typical', str(test.index[0])),
                ('false_or_missed_warning' if len(wrong) else 'largest_error', str(failure))]
    selected_ids = list(dict.fromkeys(w for _, w in examples))
    selected = test.loc[[int(w) for w in selected_ids]]
    cache_key = (str(root), checked['run']['signature'], tuple(selected_ids))
    if cache_key not in _DEMO_CACHE:
        features = joblib.load(folder/'features.joblib')
        cache_meta = json.loads((root/'sentiment/cache_bert_manifest.json').read_text())
        threshold = json.loads((root/'sentiment/thresholds_bert.json').read_text())['thresholds'][0]
        signal_key = hashlib.sha256(pd.util.hash_pandas_object(
            df[['product_id', 'date', 'point', 'text_id']], index=True).to_numpy().tobytes()
            + json.dumps({'threshold': threshold, 'checkpoint': cache_meta['fingerprint'],
                          'near_cap': cfg['overlap']['max_candidates']}, sort_keys=True).encode()
            + digest(ROOT/'src/features.py').encode()).hexdigest()
        path = root/f'feature_cache/signals_{signal_key}.joblib'
        require(path.exists(), 'Cached signals are required; no recomputation fallback.')
        ids = np.unique(np.concatenate(selected.history_ids.to_list()))
        require(set(df.loc[ids, 'text_id']) <= set(features.embedding_cache), 'Selected cached representations missing.')
        signals = joblib.load(path).loc[ids]
        arrays = features.transform(df, selected, signals, fit=False)
        metadata = json.loads((folder/'G_13.json').read_text())
        arrays = variant_arrays(arrays, metadata['cross_columns'])
        model = Fusion(arrays['text'].shape[1], arrays['numeric'].shape[1], arrays['cross'].shape[1], cfg, metadata['mode'])
        model.load_state_dict(torch.load(folder/'G_13.pt', map_location='cpu', weights_only=True))
        model.eval()
        _DEMO_CACHE.clear()
        _DEMO_CACHE[cache_key] = (model, arrays)
    model, arrays = _DEMO_CACHE[cache_key]
    degraded = {k: v.copy() for k, v in arrays.items()}
    degraded['numeric'][:] = 0
    degraded['cross'][:] = 0
    degraded['mask'][:, 1] = 0
    forward_start = time.perf_counter()
    normal_live, missing_live = predict(model, arrays), predict(model, degraded)
    forward_seconds = time.perf_counter()-forward_start
    replay, live = [], []
    for label, wid in examples:
        i = selected_ids.index(wid)
        saved = clean[clean.window_id.eq(wid)].iloc[0]
        saved_missing = missing[missing.window_id.eq(wid)].iloc[0]
        require(np.isclose(normal_live[i], saved.prediction, atol=1e-5, rtol=1e-5)
                and np.isclose(missing_live[i], saved_missing.prediction, atol=1e-5, rtol=1e-5), 'Live/cache prediction mismatch.')
        replay.append(dict(example=label, window_id=wid, observed_target=float(saved.target),
                           saved_normal_prediction=float(saved.prediction),
                           saved_missing_numeric_prediction=float(saved_missing.prediction)))
        live.append(dict(example=label, history_reviews=len(selected.loc[int(wid)].history_ids),
                         actual_small_head_normal=float(normal_live[i]),
                         actual_small_head_missing_numeric=float(missing_live[i])))
    return {'saved_replay': pd.DataFrame(replay), 'actual_head_forward': pd.DataFrame(live),
            'forward_seconds': forward_seconds, 'total_seconds_including_io': time.perf_counter()-started,
            'scope': 'Frozen G seed 13; selected cached histories only; no BERT inference; no future targets as inputs.'}


def _checks_main():
    import argparse
    parser = argparse.ArgumentParser(description='Verify final archive without training or inference.')
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    from .data import load_config, private
    import joblib
    cfg = load_config(args.config)
    root = private(cfg)
    # Load existing trusted project caches only; no cache repair or recomputation.
    checked = validate_archive(cfg, joblib.load(root/'workflow/main.joblib'),
                               joblib.load(root/'workflow/windows_full.joblib'))
    print(checked['metrics'].groupby(['scenario', 'model']).mae.mean())


if __name__ == '__main__':
    _checks_main()

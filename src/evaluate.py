"""Forecast experiment matrix, raw-input stress tests, costs and report figures."""
import copy
import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.metrics import average_precision_score, f1_score

from .data import ROOT, private, require, save_json, text_id, file_digest, select_smoke_windows
from .features import WindowFeatures, review_signals, causal_suspicion, add_near_repetition
from .models import Fusion, fit_forecaster, predict
from .sentiment import read_scores, cache_scores


@contextmanager
def resource_measurement(output, label):
    """Sample process RSS every 100ms; reports sampled peak, not exact allocation peak."""
    stop = threading.Event()
    process = psutil.Process()
    samples = []
    def sample():
        while not stop.is_set():
            samples.append(process.memory_info().rss)
            stop.wait(.1)
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    status = 'failed'
    try:
        yield
        status = 'completed by user execution'
    finally:
        stop.set(); thread.join()
        save_json(output, {'stage': label, 'status': status, 'seconds': time.perf_counter()-started,
                           'sampled_peak_rss_bytes': int(max(samples)) if samples else process.memory_info().rss,
                           'rss_sampling_seconds': .1, 'pid': os.getpid(),
                           'cuda_peak_allocated_bytes': int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
                           'cuda_device': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                           'cpu': __import__('platform').processor(), 'platform': __import__('platform').platform(),
                           'logical_cpu_count': psutil.cpu_count(), 'system_ram_bytes': int(psutil.virtual_memory().total),
                           'python': __import__('sys').version})


def metrics(y, prediction, threshold):
    y, prediction = np.asarray(y), np.asarray(prediction)
    result = {'mae': float(np.abs(y-prediction).mean()),
              'rmse': float(np.sqrt(np.mean((y-prediction)**2))), 'n': len(y)}
    event = y >= threshold
    result['risk_positive_n'] = int(event.sum())
    if len(np.unique(event)) == 2:
        result['pr_auc_average_precision'] = float(average_precision_score(event, prediction))
        result['risk_f1'] = float(f1_score(event, prediction >= threshold, zero_division=0))
    else:
        result['pr_auc_average_precision'] = None
        result['risk_f1'] = None
    return result


def make_signals(df, cfg, backend='bert', smoke=False):
    threshold_file = private(cfg)/f'sentiment/thresholds_{backend}.json'
    if smoke and not threshold_file.exists():
        threshold = .5  # Diagnostic default only: never written as human calibration.
    else:
        require(threshold_file.exists(), 'Supply human calibration labels, then freeze thresholds before forecasting.')
        threshold = json.loads(threshold_file.read_text())['thresholds'][0]
    cache_meta = json.loads((private(cfg)/f'sentiment/cache_{backend}_manifest.json').read_text())
    signal_key = hashlib.sha256(pd.util.hash_pandas_object(
        df[['product_id', 'date', 'point', 'text_id']], index=True).to_numpy().tobytes() +
        json.dumps({'threshold': threshold, 'checkpoint': cache_meta['fingerprint'],
                    'near_cap': cfg['overlap']['max_candidates']}, sort_keys=True).encode() +
        file_digest(ROOT/'src/features.py').encode()).hexdigest()
    signal_path = private(cfg)/f'feature_cache/signals_{signal_key}.joblib'
    if signal_path.exists():
        return joblib.load(signal_path)
    signals = review_signals(df, read_scores(cfg, backend), threshold)
    signals['suspicion'] = causal_suspicion(df)
    # Cache similarity work independently of ratings and sentiment thresholds.
    near_key = hashlib.sha256(pd.util.hash_pandas_object(
        df[['product_id', 'date', 'text_id']], index=True).to_numpy().tobytes() +
        str(cfg['overlap']['max_candidates']).encode() +
        file_digest(ROOT/'src/features.py').encode()).hexdigest()
    near_path = private(cfg)/f'feature_cache/near_{near_key}.joblib'
    if near_path.exists():
        near, truncated = joblib.load(near_path)
    else:
        near, truncated = add_near_repetition(df, cfg)
        near_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump((near, truncated), near_path)
    signals['near_repeat'] = near
    save_json(private(cfg)/('audit/smoke/near_search.json' if smoke else 'audit/near_search.json'), {'truncated_history_queries': truncated,
                                                   'method': 'same-product prior-30-day bounded hashing cosine'})
    signal_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(signals, signal_path.with_suffix('.tmp'))
    signal_path.with_suffix('.tmp').replace(signal_path)
    return signals


def variant_arrays(arrays, columns):
    result = {k: v.copy() for k, v in arrays.items()}
    result['cross'] = result['cross'][:, columns]
    return result


def paired_bootstrap(predictions, cfg):
    clean = predictions[predictions.scenario.eq('clean')]
    means = clean.groupby(['model', 'window_id', 'product_id']).agg(prediction=('prediction', 'mean'), target=('target', 'first')).reset_index()
    reference = means[means.model.eq('F')].set_index('window_id')
    rng = np.random.default_rng(cfg['seeds'][0]); records = []
    for name, g in means.groupby('model'):
        if name == 'F':
            continue
        aligned = g.set_index('window_id').join(reference[['prediction']].rename(columns={'prediction': 'reference'}), how='inner')
        aligned['difference'] = np.abs(aligned.prediction-aligned.target)-np.abs(aligned.reference-aligned.target)
        ids = aligned.product_id.unique()
        grouped = {p: aligned.loc[aligned.product_id.eq(p), 'difference'].to_numpy() for p in ids}
        draws = []
        for _ in range(cfg['bootstrap_repetitions']):
            selected = rng.choice(ids, size=len(ids), replace=True)
            draws.append(float(np.concatenate([grouped[p] for p in selected]).mean()))
        records.append({'model': name, 'reference': 'F', 'mae_difference': float(aligned.difference.mean()),
                        'ci_low': float(np.quantile(draws, .025)), 'ci_high': float(np.quantile(draws, .975)),
                        'products': len(ids), 'note': 'product-cluster paired bootstrap, seed-averaged predictions'})
    return pd.DataFrame(records)


def corrupt_inputs(df, windows, scenario, level, seed):
    """Change historical inputs only; targets in windows remain untouched."""
    altered = df.copy()
    ids = np.unique(np.concatenate(windows.history_ids.to_list()))
    rng = np.random.default_rng(seed)
    selected = rng.choice(ids, size=round(len(ids)*level), replace=False)
    if scenario == 'missing_text':
        altered.loc[selected, 'comment'] = ''
    elif scenario == 'rating_corruption':
        delta = rng.choice([-1, 1], size=len(selected))
        altered.loc[selected, 'point'] = np.clip(altered.loc[selected, 'point'].to_numpy()+delta, 1, 5)
    elif scenario == 'text_corruption':
        for idx in selected:
            text = altered.loc[idx, 'comment']
            altered.loc[idx, 'comment'] = text[:max(1, len(text)//2)]
    elif scenario == 'conflicting':
        altered.loc[selected, 'point'] = 6-altered.loc[selected, 'point']
    elif scenario == 'synthetic_visibility':
        altered.loc[selected, 'comment'] = altered.loc[selected, 'comment'] + ' Üstte görünsün diye beş yıldız verdim, ürün bozuk.'
        altered.loc[selected, 'point'] = 5
    elif scenario == 'synthetic_marketing':
        altered.loc[selected, 'comment'] = 'Bu harika ürünü hemen alın kaçırmayın herkese tavsiye ederim'
        altered.loc[selected, 'point'] = 5
    else:
        raise ValueError(scenario)
    altered['text_id'] = altered.comment.map(text_id)
    return altered


def full_evaluation(df, windows, cfg, smoke=False, robustness='original'):
    require(robustness in ['original', 'reduced'], 'Unknown robustness protocol.')
    source_rows = len(df)
    if smoke:
        cfg = copy.deepcopy(cfg)
        cfg['epochs'] = min(5, cfg['epochs'])
        cfg['patience'] = min(2, cfg['patience'])
    folder = private(cfg)/('smoke' if smoke else 'forecast')
    folder.mkdir(parents=True, exist_ok=True)
    signature_config = copy.deepcopy(cfg)
    signature_config['sentiment'].pop('inference_batch_size', None)
    signature_data = {'config': signature_config, 'smoke': smoke,
                      'frame': hashlib.sha256(pd.util.hash_pandas_object(df[['product_id', 'date', 'point', 'text_id']], index=True).to_numpy().tobytes()).hexdigest(),
                      'windows': hashlib.sha256(windows.drop(columns='history_ids').to_json(date_format='iso').encode()).hexdigest(),
                      'code': {name: file_digest(ROOT/f'src/{name}.py') for name in ['data', 'features', 'models', 'evaluate']}}
    if robustness == 'reduced' and not smoke:
        signature_data['robustness_protocol'] = 'reduced_3_combinations'
    threshold_path = private(cfg)/'sentiment/thresholds_bert.json'
    signature_data['threshold'] = file_digest(threshold_path) if threshold_path.exists() else 'diagnostic_0.5'
    cache_meta = private(cfg)/'sentiment/cache_bert_manifest.json'
    signature_data['sentiment'] = (json.loads(cache_meta.read_text())['fingerprint'] if cache_meta.exists()
                                   else file_digest(private(cfg)/'sentiment/training_manifest.json'))
    # Smoke obtains a cache identity before fixing the experiment receipt, but only
    # for its selected histories, never for the whole main corpus.
    if smoke:
        windows = select_smoke_windows(df, windows, cfg)
        ids = np.unique(np.concatenate(windows.history_ids.to_list()))
        df = df.loc[ids].copy()  # Only selected intact histories need sentiment inference.
        cache_scores(cfg, df, 'bert')
        signature_data['sentiment'] = json.loads(cache_meta.read_text())['fingerprint']
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    receipt = folder/'run_manifest.json'
    if receipt.exists():
        require(json.loads(receipt.read_text())['signature'] == signature,
                'Experiment inputs/config/code changed. Do not mix outputs; review a separate run directory.')
    else:
        require(not list(folder.glob('*.pt')), 'Legacy forecasting weights have no verifiable run manifest.')
        save_json(receipt, {'signature': signature, 'inputs': signature_data})
    if (folder/'complete.json').exists():
        return pd.read_csv(folder/'metrics.csv')
    parts = folder/'parts'
    parts.mkdir(exist_ok=True)
    # Keep no-target and sparse-target windows in private audit; primary matrix uses identical rows.
    active = windows[windows.primary].copy()
    active['window_id'] = active.index.astype(str)
    train = active[active.split.eq('train')]
    validation = active[active.split.eq('validation')]
    test = active[active.split.eq('test')]
    signals = make_signals(df, cfg, smoke=smoke)
    feature_path = folder/'features.joblib'
    features = joblib.load(feature_path) if feature_path.exists() else WindowFeatures(cfg).fit(df, train)
    arrays = {}
    for split, g in [('train', train), ('validation', validation), ('test', test)]:
        arrays[split] = features.transform(df, g, signals, fit=split == 'train')
    if not feature_path.exists():
        joblib.dump(features, folder/'features.tmp')
        (folder/'features.tmp').replace(feature_path)
    # Optional support is determined exclusively from training histories.
    support = {}
    for name, column in [('visibility', 'visibility'), ('suspicion', 'suspicion')]:
        flags = train.history_ids.map(lambda ids: bool((signals.loc[ids, column] > 0).any()))
        support[name] = bool(flags.sum() >= cfg['optional_min_windows'] and train.loc[flags, 'product_id'].nunique() >= cfg['optional_min_products'])
    save_json(folder/'optional_support.json', support)
    base_columns = list(range(8))
    optional = ([8] if support['visibility'] else []) + ([9, 10] if support['suspicion'] else [])
    variants = {'T': ('text', []), 'N': ('numeric', []), 'F': ('standard', []),
                'C': ('standard', base_columns), 'G': ('gated', base_columns),
                'G_no_conflict': ('gated', [])}
    if optional:
        variants['G_plus'] = ('gated', base_columns+optional)
        if support['visibility']:
            variants['G_plus_no_visibility'] = ('gated', base_columns+[i for i in optional if i != 8])
        if support['suspicion']:
            variants['G_plus_no_suspicion'] = ('gated', base_columns+[i for i in optional if i not in [9, 10]])
    predictions, models = [], {}
    def record(name, seed, scenario, g, pred):
        for row, value in zip(g.itertuples(), pred):
            predictions.append({'model': name, 'seed': seed, 'scenario': scenario, 'window_id': row.window_id,
                                'product_id': row.product_id, 't': row.t, 'target': row.target,
                                'future_n': row.future_n, 'prediction': float(value)})
    # Raw persistence is computed before feature scaling.
    persistence = lambda g: np.asarray([df.loc[ids, 'point'].le(2).mean() for ids in g.history_ids])
    record('B0', 0, 'clean', test, np.full(len(test), train.target.mean()))
    record('B1', 0, 'clean', test, persistence(test))
    # Literature-inspired fixed hybrid risk; not a Scrape2Repute replication.
    text_risk = np.asarray([signals.loc[ids, 'negative_score'].mean() for ids in test.history_ids])
    text_risk = np.nan_to_num(text_risk, nan=float(train.target.mean()))
    record('Hybrid_fixed', 0, 'clean', test, .5*persistence(test)+.5*text_risk)
    seeds = cfg['seeds'][:1] if smoke else cfg['seeds']
    for seed in seeds:
        for name, (mode, columns) in variants.items():
            a = {s: variant_arrays(v, columns) for s, v in arrays.items()}
            model_meta = folder/f'{name}_{seed}.json'
            model_weights = folder/f'{name}_{seed}.pt'
            if model_meta.exists():
                require(model_weights.exists(), 'Completed forecast metadata lacks weights.')
                model = Fusion(a['train']['text'].shape[1], a['train']['numeric'].shape[1],
                               a['train']['cross'].shape[1], cfg, mode)
                model.load_state_dict(torch.load(model_weights, map_location='cpu', weights_only=True))
                model.eval()
            else:
                with resource_measurement(folder/f'resources/train_{name}_{seed}.json', f'train {name} seed {seed}'):
                    model, info = fit_forecaster(a['train'], train.target.to_numpy(), a['validation'], validation.target.to_numpy(), cfg, seed, mode)
                temporary = folder/f'{name}_{seed}.tmp'
                torch.save(model.state_dict(), temporary); temporary.replace(model_weights)
                save_json(model_meta, {'fit': info, 'mode': mode, 'cross_columns': columns,
                                      'registered_parameters': sum(p.numel() for p in model.parameters())})
            models[name, seed] = model
            prediction_part = parts/f'clean_{name}_{seed}.csv'
            if prediction_part.exists():
                predictions.extend(pd.read_csv(prediction_part, dtype={'window_id': str, 'product_id': str}).to_dict('records'))
            else:
                start_part = len(predictions)
                with resource_measurement(folder/f'resources/inference_{name}_{seed}.json', f'features-ready inference {name}'):
                    pred = predict(model, a['test'])
                record(name, seed, 'clean', test, pred)
                pd.DataFrame(predictions[start_part:]).to_csv(prediction_part.with_suffix('.tmp'), index=False)
                prediction_part.with_suffix('.tmp').replace(prediction_part)
    scenarios = [('missing_text', v) for v in [.25, .5, 1.]] + [('missing_numeric', 1.)]
    scenarios += [(name, v) for name in ['rating_corruption', 'text_corruption'] for v in [.1, .3]]
    scenarios += [('conflicting', .3), ('synthetic_visibility', .1), ('synthetic_marketing', .1)]
    if smoke:
        scenarios = [('missing_numeric', 1.)]
    elif robustness == 'reduced':
        scenarios = [('missing_text', .25), ('missing_numeric', 1.), ('missing_text', 1.)]
    for scenario, level in scenarios:
        for seed in (seeds[:1] if robustness == 'reduced' and not smoke else seeds):
            part = parts/f'{scenario}_{level}_{seed}.csv'
            if part.exists():
                predictions.extend(pd.read_csv(part, dtype={'window_id': str, 'product_id': str}).to_dict('records'))
                continue
            start_part = len(predictions)
            with resource_measurement(folder/f'resources/stress_{scenario}_{level}_{seed}.json', scenario):
                if scenario == 'missing_numeric' or (robustness == 'reduced' and scenario == 'missing_text' and level == 1.):
                    stress = {k: v.copy() for k, v in arrays['test'].items()}
                    stress['cross'][:] = 0
                    if scenario == 'missing_numeric':
                        stress['numeric'][:] = 0; stress['mask'][:, 1] = 0
                    else:
                        stress['text'][:] = 0; stress['mask'][:, 0] = 0; stress['mask'][:, 2] = 0
                else:
                    altered = corrupt_inputs(df, test, scenario, level, seed)
                    if scenario in ['text_corruption', 'synthetic_visibility', 'synthetic_marketing']:
                        cache_scores(cfg, altered, 'bert')
                    altered_signals = make_signals(altered, cfg, smoke=smoke)
                    stress = features.transform(altered, test, altered_signals)
                record('B0', seed, f'{scenario}_{level}', test, np.full(len(test), train.target.mean()))
                if scenario != 'missing_numeric':
                    record('B1', seed, f'{scenario}_{level}', test,
                           persistence(test) if robustness == 'reduced' and scenario == 'missing_text' and level == 1.
                           else np.asarray([altered.loc[ids, 'point'].le(2).mean() for ids in test.history_ids]))
                for name, (_, columns) in variants.items():
                    # A unimodal model with its only modality absent must abstain.
                    if name == 'N' and scenario == 'missing_numeric':
                        continue
                    if name == 'T' and scenario == 'missing_text' and level == 1.:
                        continue
                    record(name, seed, f'{scenario}_{level}', test,
                           predict(models[name, seed], variant_arrays(stress, columns)))
            pd.DataFrame(predictions[start_part:]).to_csv(part.with_suffix('.tmp'), index=False)
            part.with_suffix('.tmp').replace(part)
    frame = pd.DataFrame(predictions)
    frame['window_id'] = frame.window_id.astype(str)
    frame.to_csv(folder/'predictions.csv', index=False)
    summary = []
    for (name, seed, scenario), g in frame.groupby(['model', 'seed', 'scenario']):
        row = {'model': name, 'seed': seed, 'scenario': scenario,
               'diagnostic_only': smoke, 'observation_protocol': cfg['coverage_mode'],
               **metrics(g.target, g.prediction, cfg['risk_threshold'])}
        row['weighted_mae'] = float(np.average(np.abs(g.target-g.prediction), weights=g.future_n))
        row['product_macro_mae'] = float(g.assign(error=np.abs(g.target-g.prediction)).groupby('product_id').error.mean().mean())
        summary.append(row)
    pd.DataFrame(summary).to_csv(folder/'metrics.csv', index=False)
    paired_bootstrap(frame, cfg).to_csv(folder/'paired_bootstrap.csv', index=False)
    # Natural conflict and sparse-volume failure strata; keep text examples private.
    clean = frame[frame.scenario.eq('clean')].copy()
    clean['absolute_error'] = np.abs(clean.target-clean.prediction)
    clean['risk_outcome'] = np.select([
        (clean.target >= cfg['risk_threshold']) & (clean.prediction >= cfg['risk_threshold']),
        (clean.target < cfg['risk_threshold']) & (clean.prediction >= cfg['risk_threshold']),
        (clean.target >= cfg['risk_threshold']) & (clean.prediction < cfg['risk_threshold'])], ['true_warning', 'false_warning', 'missed_warning'], default='true_nonwarning')
    clean.sort_values('absolute_error', ascending=False).groupby('model').head(20).to_csv(folder/'failure_windows.csv', index=False)
    for s, group in test.groupby(test.history_ids.map(lambda ids: bool((signals.loc[ids, 'negative_detected'].eq(1) & df.loc[ids, 'point'].ge(4)).any()))):
        subset = clean[clean.window_id.isin(group.window_id)]
        subset.groupby('model').absolute_error.agg(['mean', 'count']).to_csv(folder/f'natural_conflict_{s}.csv')
    # Evaluate sparse observed futures separately using the same fitted models.
    sparse_windows = windows[(windows.split == 'test') & (windows.future_n > 0) & ~windows.primary].copy()
    sparse_rows = []
    if len(sparse_windows) and not smoke:
        sa = features.transform(df, sparse_windows, signals)
        for (name, seed), model in models.items():
            pred = predict(model, variant_arrays(sa, variants[name][1]))
            sparse_rows.append({'model': name, 'seed': seed, **metrics(sparse_windows.target, pred, cfg['risk_threshold'])})
    save_json(folder/'sparse_future_metrics.json', sparse_rows)
    save_json(folder/'config.json', cfg)
    save_json(folder/'artifact_sizes.json', {p.name: p.stat().st_size for p in folder.glob('*') if p.is_file()})
    completion = {'status': 'executed by user', 'smoke_only': smoke,
                                     'robustness_protocol': robustness,
                                     'original_full_robustness_complete': not smoke and robustness == 'original',
                                     'stress_seed_note': 'one seed; two whole-modality masks and raw 25% text removal' if robustness == 'reduced' and not smoke else 'see prediction parts',
                                     'observation_protocol': cfg['coverage_mode'],
                                     'threshold_note': 'smoke may use 0.5 without human calibration; full requires frozen human thresholds' if smoke else 'human calibrated',
                                     'full_experiment_scope_changed': False, 'sentiment_backend': 'bert',
                                     'source_rows': source_rows, 'processed_history_rows': len(df),
                                     'abstentions': 'T on fully missing text; N on missing numeric; both missing always refused'}
    if robustness == 'reduced' and not smoke:
        selected_files = [f'{s}_{v}_{seeds[0]}.csv' for s, v in scenarios]
        save_json(folder/'reduced_robustness_protocol.json', {
            'status': 'completed', 'run_signature': signature,
            'main_model_seed_runs': len(variants)*len(seeds),
            'selected_part_files': selected_files, 'seeds_for_stress': seeds[:1],
            'selected_stress_combinations': 3, 'original_planned_stress_combinations': 33,
            'original_full_robustness_complete': False,
            'selection_basis': 'fixed protocol, not selected from test performance',
            'input_level_note': '25% text removal at raw review level; two full branch masks with dependent cross features suppressed',
            'selected_part_sha256': {name: file_digest(parts/name) for name in selected_files},
            'output_sha256': {name: file_digest(folder/name) for name in
                              ['predictions.csv', 'metrics.csv', 'paired_bootstrap.csv', 'failure_windows.csv']}})
    # A completion marker is durable only after every required protocol receipt.
    save_json(folder/'complete.json', completion)
    return pd.DataFrame(summary)


def descriptive_outputs(df, windows, cfg):
    folder = private(cfg)/'analysis'
    folder.mkdir(parents=True, exist_ok=True)
    signals = make_signals(df, cfg)
    joined = df[['product_id', 'date', 'point', 'text_id']].join(signals)
    joined['month'] = joined.date.dt.to_period('M').astype(str)
    cols = ['point', 'negative_score', 'positive_score', 'visibility', 'suspicion', 'near_repeat'] + [c for c in signals if c.startswith('topic_')]
    joined.groupby(['product_id', 'month'])[cols].mean().to_csv(folder/'product_month_signals.csv')
    rows = []
    for r in windows.itertuples():
        g = joined.loc[r.history_ids]
        scored = g[g.positive_score.notna()]
        delta = (scored.point.to_numpy()-1)/4 - scored.positive_score.to_numpy()
        discrepancy_high = float(np.maximum(delta, 0).mean()) if len(scored) else None
        discrepancy_low = float(np.maximum(-delta, 0).mean()) if len(scored) else None
        high = g[g.point.ge(4) & g.negative_score.notna()]
        n = len(high); k = int(high.negative_detected.sum())
        rate = k/n if n else None
        # Wilson interval is descriptive; repeated/clustered reviews can invalidate iid coverage.
        if n:
            z = 1.96; center = (rate+z*z/(2*n))/(1+z*z/n)
            half = z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
            low, high_ci = center-half, center+half
        else:
            low, high_ci = None, None
        rows.append({'product_id': r.product_id, 't': r.t, 'hdi': rate, 'high_text_n': n,
                     'discrepancy_high': discrepancy_high, 'discrepancy_low': discrepancy_low,
                     'scored_text_n': len(scored),
                     'wilson_low_descriptive': low, 'wilson_high_descriptive': high_ci,
                     'visibility': float(g.visibility.mean()), 'suspicion': float(g.suspicion.mean())})
    pd.DataFrame(rows).to_csv(folder/'hdi_windows.csv', index=False)
    # Typical and difficult candidates: humans inspect; no automatic truth claims.
    sample = joined.assign(text=df.comment)
    sample[(sample.point >= 4) & (sample.negative_detected == 1)].head(50).to_csv(folder/'hidden_dissatisfaction_candidates.csv', index=False)
    sample[sample.visibility > 0].head(50).to_csv(folder/'visibility_candidates.csv', index=False)
    sample.sort_values('suspicion', ascending=False).head(50).to_csv(folder/'suspicion_candidates.csv', index=False)


def figures(cfg):
    """Export only aggregate tables and figures after actual full execution."""
    folder = private(cfg)/'forecast'
    require((folder/'complete.json').exists(), 'Full evaluation has not completed.')
    out = ROOT/'results'
    (out/'figures').mkdir(parents=True, exist_ok=True)
    (out/'tables').mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(folder/'metrics.csv')
    table.to_csv(out/'tables/metrics.csv', index=False)
    pd.read_csv(folder/'paired_bootstrap.csv').to_csv(out/'tables/paired_bootstrap.csv', index=False)
    for scenario in table.scenario.unique():
        g = table[table.scenario.eq(scenario)].groupby('model').mae.agg(['mean', 'std']).fillna(0)
        ax = g['mean'].plot.bar(yerr=g['std'], figsize=(11, 5), ylabel='MAE', title=scenario)
        ax.figure.tight_layout(); ax.figure.savefig(out/f'figures/{scenario}.png', dpi=160); plt.close(ax.figure)
    analysis = private(cfg)/'analysis'
    if (analysis/'hdi_windows.csv').exists():
        hdi = pd.read_csv(analysis/'hdi_windows.csv')
        ax = hdi.hdi.dropna().plot.hist(bins=25, title='HDI (automatic negative-aspect presence)', xlabel='HDI')
        ax.figure.tight_layout(); ax.figure.savefig(out/'figures/hdi.png', dpi=160); plt.close(ax.figure)
        ax = hdi.suspicion.plot.hist(bins=25, title='Review suspicion window means')
        ax.figure.tight_layout(); ax.figure.savefig(out/'figures/suspicion.png', dpi=160); plt.close(ax.figure)
        monthly = pd.read_csv(analysis/'product_month_signals.csv')
        group = monthly.groupby('month').mean(numeric_only=True)
        ax = group[['point', 'negative_score']].plot(secondary_y='negative_score', figsize=(10, 4), title='Product-month mean rating and complaint signal')
        ax.figure.tight_layout(); ax.figure.savefig(out/'figures/time_trends.png', dpi=160); plt.close(ax.figure)
    return out

# Post-hoc supplementary analysis; no training or model inference.
def _bts_final_supplement():
    import copy
    import hashlib
    import json
    import sqlite3
    import time
    from contextlib import closing
    from datetime import datetime, timezone
    from pathlib import Path
    import joblib
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from IPython.display import display
    from sklearn.metrics import average_precision_score, precision_recall_curve
    from src.data import file_digest, text_id
    started = time.perf_counter()
    required = ['df', 'windows', 'cfg', 'PRIVATE', 'PROJECT']
    assert all((k in globals() for k in required)), 'Load the final notebook context first: df, windows, cfg, PRIVATE, PROJECT. No data or model regeneration is performed.'
    root, project = (Path(PRIVATE), Path(PROJECT))
    folder = root / 'forecast'
    run = json.loads((folder / 'run_manifest.json').read_text())
    protocol = json.loads((folder / 'reduced_robustness_protocol.json').read_text())
    config = copy.deepcopy(cfg)
    config['sentiment'].pop('inference_batch_size', None)
    assert run['inputs']['config'] == config and run['inputs']['smoke'] is False
    assert protocol['status'] == 'completed'
    assert protocol['run_signature'] == run['signature']
    assert protocol['seeds_for_stress'] == [13]
    expected_stress = {'missing_text_0.25_13.csv', 'missing_numeric_1.0_13.csv', 'missing_text_1.0_13.csv'}
    assert set(protocol['selected_part_files']) == expected_stress
    from src.delivery import compatible_digest, public_summary
    assert all((compatible_digest(k, v) for k, v in run['inputs']['code'].items())), 'Source identity mismatch.'
    frame_hash = hashlib.sha256(pd.util.hash_pandas_object(df[['product_id', 'date', 'point', 'text_id']], index=True).to_numpy().tobytes()).hexdigest()
    window_hash = hashlib.sha256(windows.drop(columns='history_ids').to_json(date_format='iso').encode()).hexdigest()
    assert run['inputs']['frame'] == frame_hash, 'Main data identity mismatch.'
    assert run['inputs']['windows'] == window_hash, 'Window identity mismatch.'
    threshold_path = root / 'sentiment/thresholds_bert.json'
    frozen = json.loads(threshold_path.read_text())
    cache_meta = json.loads((root / 'sentiment/cache_bert_manifest.json').read_text())
    assert run['inputs']['threshold'] == file_digest(threshold_path)
    assert run['inputs']['sentiment'] == cache_meta['fingerprint']
    threshold = float(frozen['thresholds'][0])
    risk = float(cfg['risk_threshold'])
    assert risk == 0.2, 'The fixed risk threshold differs; no automatic change was made.'
    seeds = list(cfg['seeds'])
    assert seeds == [13, 42, 2026]
    truth = windows[windows.primary & windows['split'].eq('test')].copy()
    truth['window_id'] = truth.index.astype(str)
    truth['product_id'] = truth.product_id.astype(str)
    truth = truth.set_index('window_id', drop=False)
    assert len(truth) and truth.index.is_unique
    truth['t'] = pd.to_datetime(truth.t)

    def read_predictions(path):
        return pd.read_csv(path, dtype={'window_id': str, 'product_id': str})

    def validate(g):
        assert not g.duplicated(['model', 'seed', 'scenario', 'window_id']).any()
        assert np.isfinite(g.prediction).all() and g.prediction.between(0, 1).all()
        for _, z in g.groupby(['model', 'seed', 'scenario']):
            assert set(z.window_id) == set(truth.index), 'Missing or different test windows.'
            ref = truth.loc[z.window_id]
            assert np.allclose(z.target, ref.target, rtol=0, atol=1e-12)
            assert np.array_equal(z.product_id, ref.product_id)
            assert np.array_equal(z.future_n, ref.future_n)
            assert np.array_equal(pd.to_datetime(z.t), ref.t)
    predictions_path = folder / 'predictions.csv'
    assert file_digest(predictions_path) == protocol['output_sha256']['predictions.csv'], 'Prediction file digest mismatch.'
    pred = read_predictions(predictions_path)
    validate(pred)
    clean = pred[pred.scenario.eq('clean')].copy()
    names = ['B0', 'B1', 'Hybrid_fixed', 'T', 'N', 'F', 'C', 'G', 'G_no_conflict', 'G_plus', 'G_plus_no_visibility', 'G_plus_no_suspicion']
    assert set(clean.model) == set(names), 'Unexpected clean model matrix.'
    for name, z in clean.groupby('model'):
        assert set(z.seed) == ({0} if name in ['B0', 'B1', 'Hybrid_fixed'] else set(seeds))
    expected_scenarios = {'missing_text_0.25', 'missing_numeric_1.0', 'missing_text_1.0'}
    assert set(pred.scenario) == {'clean'} | expected_scenarios
    for filename in sorted(expected_stress):
        path = folder / 'parts' / filename
        assert file_digest(path) == protocol['selected_part_sha256'][filename]
        part = read_predictions(path)
        validate(part)
        assert set(part.seed) == {13}
        scenario = part.scenario.iloc[0]
        a = part.sort_values(['model', 'window_id']).reset_index(drop=True)
        b = pred[pred.scenario.eq(scenario)].sort_values(['model', 'window_id']).reset_index(drop=True)
        assert a[['model', 'seed', 'window_id']].equals(b[['model', 'seed', 'window_id']])
        assert np.allclose(a.prediction, b.prediction, rtol=0, atol=1e-12)

    def binary_counts(y, p):
        y, p = (np.asarray(y, dtype=bool), np.asarray(p, dtype=bool))
        tn, fp = (int((~y & ~p).sum()), int((~y & p).sum()))
        fn, tp = (int((y & ~p).sum()), int((y & p).sum()))
        return dict(TN=tn, FP=fp, FN=fn, TP=tp, precision=tp / (tp + fp) if tp + fp else np.nan, recall=tp / (tp + fn) if tp + fn else np.nan, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan)

    def regression_metrics(z):
        error = np.abs(z.target.to_numpy() - z.prediction.to_numpy())
        y = z.target.to_numpy() >= risk
        return dict(n=len(z), positive_events=int(y.sum()), event_prevalence=float(y.mean()), mae=float(error.mean()), rmse=float(np.sqrt(np.mean(error ** 2))), product_macro_mae=float(pd.Series(error, index=z.product_id).groupby(level=0).mean().mean()), average_precision=float(average_precision_score(y, z.prediction)) if len(np.unique(y)) == 2 else np.nan, **binary_counts(y, z.prediction.to_numpy() >= risk))
    metric_rows, zero_rows = ([], [])
    for (name, seed), z in clean.groupby(['model', 'seed']):
        metric_rows.append(dict(model=name, seed=int(seed), **regression_metrics(z)))
        for label, subset in [('target_zero', z[z.target.eq(0)]), ('target_nonzero', z[z.target.gt(0)])]:
            if len(subset):
                zero_rows.append(dict(model=name, seed=int(seed), subset=label, **regression_metrics(subset)))
    metric_table = pd.DataFrame(metric_rows)
    zero_table = pd.DataFrame(zero_rows)
    event = truth.target.ge(risk)
    support = pd.DataFrame([dict(windows=len(truth), products=truth.product_id.nunique(), positive_events=int(event.sum()), negative_events=int((~event).sum()), positive_event_products=truth.loc[event, 'product_id'].nunique(), event_prevalence=float(event.mean()), target_zero=int(truth.target.eq(0).sum()), target_nonzero=int(truth.target.gt(0).sum()), future_n_min=int(truth.future_n.min()), future_n_median=float(truth.future_n.median()))])
    summary = metric_table.groupby('model').agg(seeds=('seed', 'size'), mae_mean=('mae', 'mean'), mae_seed_sd=('mae', 'std'), rmse_mean=('rmse', 'mean'), AP_mean=('average_precision', 'mean'), F1_mean=('f1', 'mean'), precision_mean=('precision', 'mean'), recall_mean=('recall', 'mean'), TP_mean=('TP', 'mean'), FP_mean=('FP', 'mean'), FN_mean=('FN', 'mean')).reindex(names).reset_index()
    ids = truth.index.to_list()
    product_codes, products = pd.factorize(truth.product_id, sort=True)
    n_products = len(products)
    assert n_products >= 5
    product_n = np.bincount(product_codes, minlength=n_products)
    repetitions = 2000
    rng = np.random.default_rng(2026)
    draws = rng.integers(0, n_products, size=(repetitions, n_products))
    weights = np.zeros((repetitions, n_products), dtype=np.int32)
    np.add.at(weights, (np.arange(repetitions)[:, None], draws), 1)
    draw_n = weights @ product_n
    y = truth.target.to_numpy()
    losses = {}
    for name in names:
        matrix = clean[clean.model.eq(name)].pivot(index='window_id', columns='seed', values='prediction').reindex(ids)
        assert matrix.notna().all().all()
        losses[name] = np.abs(matrix.to_numpy() - y[:, None]).mean(axis=1)
        assert np.isclose(losses[name].mean(), metric_table.loc[metric_table.model.eq(name), 'mae'].mean())
    comparisons = [('G', 'B1'), ('N', 'B1'), ('G', 'F'), ('G', 'N'), ('G', 'G_no_conflict'), ('C', 'F'), ('G_plus', 'G'), ('G_plus', 'G_plus_no_visibility'), ('G_plus', 'G_plus_no_suspicion')]
    boot_rows = []
    for model, reference in comparisons:
        difference = losses[model] - losses[reference]
        sums = np.bincount(product_codes, weights=difference, minlength=n_products)
        sampled = weights @ sums / draw_n
        macro = sums / product_n
        sampled_macro = weights @ macro / n_products
        boot_rows.append(dict(model=model, reference=reference, products=n_products, windows=len(ids), mae_difference=float(difference.mean()), difference_percentage_points=float(difference.mean() * 100), relative_mae_change_percent=float(difference.mean() / losses[reference].mean() * 100), ci_low=float(np.quantile(sampled, 0.025)), ci_high=float(np.quantile(sampled, 0.975)), product_macro_difference=float(macro.mean()), product_macro_ci_low=float(np.quantile(sampled_macro, 0.025)), product_macro_ci_high=float(np.quantile(sampled_macro, 0.975)), interpretation='negative favors first model; exploratory marginal 95% CI; no multiplicity correction'))
    bootstrap = pd.DataFrame(boot_rows)
    stress_rows = []
    for (scenario, name, seed), z in pred[~pred.scenario.eq('clean')].groupby(['scenario', 'model', 'seed']):
        clean_seed = 0 if name in ['B0', 'B1', 'Hybrid_fixed'] else int(seed)
        ref = clean[clean.model.eq(name) & clean.seed.eq(clean_seed)].set_index('window_id').loc[ids]
        z = z.set_index('window_id').loc[ids]
        difference = np.abs(z.prediction.to_numpy() - y) - np.abs(ref.prediction.to_numpy() - y)
        sums = np.bincount(product_codes, weights=difference, minlength=n_products)
        sampled = weights @ sums / draw_n
        m, cm = (regression_metrics(z), regression_metrics(ref))
        stress_rows.append(dict(scenario=scenario, model=name, stress_seed=int(seed), clean_seed=clean_seed, clean_mae=cm['mae'], stress_mae=m['mae'], delta_mae=m['mae'] - cm['mae'], ci_low=float(np.quantile(sampled, 0.025)), ci_high=float(np.quantile(sampled, 0.975)), clean_rmse=cm['rmse'], stress_rmse=m['rmse'], stress_FP=m['FP'], stress_FN=m['FN'], delta_FP=m['FP'] - cm['FP'], delta_FN=m['FN'] - cm['FN'], note='same trained seed; product uncertainty only; stress seed variability not estimated'))
    stress = pd.DataFrame(stress_rows)
    manual = root / 'manual'
    assert frozen['calibration_sha256'] == file_digest(manual / 'calibration.csv')
    mapping = pd.read_csv(manual / 'mapping.csv', dtype={'annotation_id': str, 'text_id': str})
    labels = pd.read_csv(manual / 'final.csv', keep_default_na=False, dtype={'annotation_id': str})
    final_mapping = mapping[mapping.partition.eq('final')]
    assert len(labels) == len(final_mapping) == 120
    assert labels.annotation_id.is_unique and final_mapping.annotation_id.is_unique
    assert set(labels.annotation_id) == set(final_mapping.annotation_id)
    calibration_mapping = mapping[mapping.partition.eq('calibration')]
    for key in ['text_id', 'normalized_id']:
        assert not set(final_mapping[key]) & set(calibration_mapping[key])
    manual_rows = final_mapping.merge(labels, on='annotation_id', validate='one_to_one')
    assert (manual_rows.text.map(text_id) == manual_rows.text_id).all()
    for column in ['negative_present', 'uncertain']:
        assert manual_rows[column].astype(str).isin(['0', '1']).all()
        manual_rows[column] = manual_rows[column].astype(int)
    assert set(manual_rows.stratum) == {'random', 'enriched'}
    manual_rows['point'] = pd.to_numeric(manual_rows.point, errors='raise')
    assert manual_rows.point.isin([1, 2, 3, 4, 5]).all()
    keys = manual_rows.text_id.unique().tolist()
    sql = 'SELECT text_id, negative AS score FROM scores WHERE fingerprint=? AND text_id IN (' + ','.join(('?' for _ in keys)) + ')'
    with closing(sqlite3.connect((root / 'sentiment/cache_bert.sqlite').resolve().as_uri() + '?mode=ro', uri=True)) as con:
        cached = pd.read_sql_query(sql, con, params=[cache_meta['fingerprint'], *keys])
    assert cached.text_id.is_unique and set(cached.text_id) == set(keys)
    manual_rows = manual_rows.merge(cached, on='text_id', validate='one_to_one')
    assert np.isfinite(manual_rows.score).all() and manual_rows.score.between(0, 1).all()
    manual_rows['Stars'] = manual_rows.point.le(2)
    manual_rows['BERT'] = manual_rows.score.ge(threshold)
    manual_rows['Stars_OR_BERT'] = manual_rows.Stars | manual_rows.BERT
    or_rows = []
    for stratum in ['random', 'enriched']:
        for subset in ['all', 'high_4_5']:
            original = manual_rows[manual_rows.stratum.eq(stratum)]
            if subset == 'high_4_5':
                original = original[original.point.ge(4)]
            z = original[original.uncertain.eq(0)]
            target = z.negative_present.eq(1)
            for method in ['Stars', 'BERT', 'Stars_OR_BERT']:
                result = binary_counts(target, z[method])
                or_rows.append(dict(stratum=stratum, subset=subset, method=method, n=len(z), uncertain_excluded=int(original.uncertain.sum()), positive_support=int(target.sum()), added_TP_vs_stars=int((target & z[method] & ~z.Stars).sum()), added_FP_vs_stars=int((~target & z[method] & ~z.Stars).sum()), added_TP_vs_BERT=int((target & z[method] & ~z.BERT).sum()), added_FP_vs_BERT=int((~target & z[method] & ~z.BERT).sum()), **result))
    or_table = pd.DataFrame(or_rows)
    signal_key = hashlib.sha256(pd.util.hash_pandas_object(df[['product_id', 'date', 'point', 'text_id']], index=True).to_numpy().tobytes() + json.dumps({'threshold': threshold, 'checkpoint': cache_meta['fingerprint'], 'near_cap': cfg['overlap']['max_candidates']}, sort_keys=True).encode() + file_digest(project / 'src/features.py').encode()).hexdigest()
    signal_path = root / f'feature_cache/signals_{signal_key}.joblib'
    assert signal_path.exists(), 'Cached signals are missing; no recomputation was performed.'
    signals = joblib.load(signal_path)
    assert signals.index.is_unique and signals.index.equals(df.index)
    assert {'negative_detected', 'negative_score', 'visibility', 'suspicion'} <= set(signals)
    hdi_path = root / 'analysis/hdi_windows.csv'
    hdi = pd.read_csv(hdi_path, dtype={'product_id': str})
    hdi['t'] = pd.to_datetime(hdi.t)
    assert not hdi.duplicated(['product_id', 't']).any()
    snapshot_date = truth.t.max()
    snapshot_windows = truth[truth.t.eq(snapshot_date)]
    snapshot_rows = []
    for w in snapshot_windows.itertuples(index=False):
        past = df.loc[w.history_ids]
        assert past.category.nunique() == 1, 'Product category is not unique.'
        high = past.point.ge(4) & past.comment.str.strip().ne('')
        n = int(high.sum())
        values = signals.loc[past.index[high], 'negative_detected']
        assert values.notna().all()
        k = int(values.sum())
        rate = k / n if n else np.nan
        saved = hdi[hdi.product_id.eq(w.product_id) & hdi.t.eq(snapshot_date)]
        assert len(saved) == 1 and int(saved.high_text_n.iloc[0]) == n
        assert np.isclose(saved.hdi.iloc[0], rate, equal_nan=True), 'HDI/cache identity mismatch.'
        snapshot_rows.append(dict(product_id=w.product_id, t=snapshot_date, category=past.category.iloc[0], mean_stars=float(past.point.mean()), total_reviews=len(past), high_text_n=n, negative_candidates=k, hdi=rate))
    snapshot = pd.DataFrame(snapshot_rows)
    eligible = snapshot[snapshot.high_text_n.ge(30)].copy()
    eligible['hdi_concern_rank'] = eligible.groupby('category').hdi.rank(ascending=False, method='average')
    eligible['rating_concern_rank'] = eligible.groupby('category').mean_stars.rank(ascending=True, method='average')
    eligible['rank_difference'] = eligible.rating_concern_rank - eligible.hdi_concern_rank
    all_pairs = []
    for category, z in eligible.groupby('category'):
        records = z.sort_values('product_id').to_dict('records')
        for i, a in enumerate(records):
            for b in records[i + 1:]:
                if abs(a['mean_stars'] - b['mean_stars']) <= 0.05 + 1e-12:
                    hi, lo = (a, b) if a['hdi'] >= b['hdi'] else (b, a)
                    all_pairs.append(dict(category=category, t=snapshot_date, high_hdi_product=hi['product_id'], low_hdi_product=lo['product_id'], high_hdi=hi['hdi'], low_hdi=lo['hdi'], hdi_gap=hi['hdi'] - lo['hdi'], high_product_stars=hi['mean_stars'], low_product_stars=lo['mean_stars'], high_product_n=hi['high_text_n'], low_product_n=lo['high_text_n']))
    pair_columns = ['category', 't', 'high_hdi_product', 'low_hdi_product', 'high_hdi', 'low_hdi', 'hdi_gap', 'high_product_stars', 'low_product_stars', 'high_product_n', 'low_product_n']
    pairs = pd.DataFrame(all_pairs, columns=pair_columns).sort_values(['hdi_gap', 'high_hdi_product', 'low_hdi_product'], ascending=[False, True, True])
    chosen, used = ([], set())
    for row in pairs.to_dict('records'):
        products_pair = {row['high_hdi_product'], row['low_hdi_product']}
        if not used & products_pair:
            chosen.append(row)
            used.update(products_pair)
        if len(chosen) == 3:
            break
    chosen_pairs = pd.DataFrame(chosen, columns=pair_columns)
    hdi_examples, topic_rows = ([], [])
    topic_columns = [c for c in signals if c.startswith('topic_')]
    for w in snapshot_windows[snapshot_windows.product_id.isin(used)].itertuples(index=False):
        past = df.loc[w.history_ids]
        high_ids = past.index[past.point.ge(4) & past.comment.str.strip().ne('')]
        z = past.loc[high_ids, ['product_id', 'date', 'point', 'text_id', 'comment']].join(signals.loc[high_ids, ['negative_detected', 'negative_score'] + topic_columns])
        for detected, limit in [(1, 2), (0, 1)]:
            candidates = z[z.negative_detected.eq(detected)].sort_values('text_id').drop_duplicates('text_id')
            sample = candidates.sample(n=min(limit, len(candidates)), random_state=2026).copy()
            sample['human_negative_present'] = ''
            sample['human_notes'] = ''
            sample['verification_status'] = 'NOT_REVIEWED; automatic candidate only'
            hdi_examples.append(sample)
        for topic in topic_columns:
            topic_rows.append(dict(product_id=w.product_id, t=snapshot_date, topic=topic, high_text_n=len(z), negative_candidate_n=int(z.negative_detected.sum()), negative_candidates_with_rule_topic=int((z.negative_detected.eq(1) & z[topic].gt(0)).sum()), note='rule co-occurrence, not verified aspect polarity'))
    topic_table = pd.DataFrame(topic_rows, columns=['product_id', 't', 'topic', 'high_text_n', 'negative_candidate_n', 'negative_candidates_with_rule_topic', 'note'])
    timeline = hdi[hdi.product_id.isin(used) & hdi.t.isin(truth.t.unique())].copy()
    timeline['hdi_supported'] = timeline.hdi.where(timeline.high_text_n.ge(30))
    rank_rows = []
    for category, z in eligible.groupby('category'):
        corr = z.hdi_concern_rank.corr(z.rating_concern_rank) if len(z) >= 3 and z.hdi_concern_rank.nunique() > 1 and (z.rating_concern_rank.nunique() > 1) else np.nan
        rank_rows.append(dict(category=category, products=len(z), rank_correlation=corr, note='descriptive within-category concern ranks; different rank is not proof of better rank'))
    rank_table = pd.DataFrame(rank_rows)
    test_start, test_end = map(pd.Timestamp, cfg['split_periods']['test'])
    test_ids = df.index[(df.date >= test_start) & (df.date < test_end)]
    pool = df.loc[test_ids, ['product_id', 'date', 'point', 'text_id', 'comment']].join(signals.loc[test_ids, ['negative_score', 'negative_detected', 'visibility', 'suspicion']])
    queue_parts = []
    groups = [('visibility_flagged', pool.visibility.gt(0), 6), ('visibility_unflagged', pool.visibility.eq(0), 6), ('suspicion_high', pool.suspicion.ge(2 / 3 - 1e-12), 4), ('suspicion_intermediate', pool.suspicion.gt(0) & pool.suspicion.lt(2 / 3 - 1e-12), 4), ('suspicion_zero', pool.suspicion.eq(0), 4)]
    queue_support = []
    for label, mask, limit in groups:
        candidates = pool[mask].sort_values(['text_id', 'product_id', 'date']).drop_duplicates('text_id')
        sample = candidates.sample(n=min(limit, len(candidates)), random_state=2026).copy()
        sample.insert(0, 'review_group', label)
        sample['human_visibility_explicit'] = ''
        sample['human_negative_present'] = ''
        sample['observable_reuse_or_burst_evidence'] = ''
        sample['human_notes'] = ''
        sample['verification_status'] = 'NOT_REVIEWED; fraud truth unavailable'
        queue_parts.append(sample)
        queue_support.append(dict(group=label, candidate_unique_texts=len(candidates), sampled=len(sample)))
    queue = pd.concat(queue_parts, ignore_index=True)
    queue.insert(0, 'review_id', [f'Q{i + 1:03d}' for i in range(len(queue))])
    out = root / 'final_supplement' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True, exist_ok=False)
    tables = dict(event_support=support, clean_metrics_by_seed=metric_table, clean_metrics_seed_mean=summary, paired_product_bootstrap=bootstrap, zero_nonzero_errors_by_seed=zero_table, same_seed_robustness=stress, stars_OR_BERT=or_table, hdi_snapshot_all=snapshot, hdi_snapshot_supported=eligible, hdi_eligible_pairs=pairs, hdi_selected_pairs=chosen_pairs, hdi_selected_time_series=timeline, hdi_rank_comparison=rank_table, hdi_selected_topic_candidates=topic_table, review_queue_support=pd.DataFrame(queue_support))
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False)
        (out / f'{name}.html').write_text(table.to_html(index=False, float_format=lambda x: f'{x:.5f}', na_rep='NA', escape=True), encoding='utf-8')
    private_output = out / 'PRIVATE_DO_NOT_PUBLISH'
    private_output.mkdir()
    queue.to_csv(private_output / 'human_review_queue.csv', index=False)
    if hdi_examples:
        pd.concat(hdi_examples, ignore_index=True).to_csv(private_output / 'hdi_selected_review_candidates.csv', index=False)

    def save_figure(fig, name):
        fig.tight_layout()
        fig.savefig(out / f'{name}.png', dpi=220, bbox_inches='tight')
        fig.savefig(out / f'{name}.pdf', bbox_inches='tight')
        plt.show()
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = np.arange(len(bootstrap))
    for i, r in enumerate(bootstrap.itertuples()):
        ax.plot([r.ci_low * 100, r.ci_high * 100], [i, i], color='#2675b7', lw=2)
        ax.plot(r.mae_difference * 100, i, 'o', color='#173b63')
    ax.axvline(0, color='black', ls='--', lw=1)
    ax.set(yticks=positions, yticklabels=bootstrap.model + ' - ' + bootstrap.reference, xlabel='MAE difference (percentage points); negative favors first model', title='Paired product bootstrap: mean seed loss, marginal 95% intervals')
    ax.invert_yaxis()
    save_figure(fig, '01_paired_bootstrap')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in ['B1', 'N', 'F', 'G']:
        for seed, z in clean[clean.model.eq(name)].groupby('seed'):
            if event.nunique() == 2:
                z = z.set_index('window_id').loc[ids]
                precision, recall, _ = precision_recall_curve(event.to_numpy(), z.prediction)
                axes[0].plot(recall, precision, alpha=0.75, label=f'{name}, seed {seed}')
    axes[0].axhline(event.mean(), color='grey', ls='--', label='Event prevalence')
    axes[0].set(xlabel='Recall', ylabel='Precision', ylim=(0, 1.05), title=f'Risk PR curves: {int(event.sum())}/{len(event)} positive windows')
    axes[0].legend(fontsize=7)
    summary.set_index('model').loc[['B1', 'N', 'F', 'G'], ['TP_mean', 'FP_mean', 'FN_mean']].rename(columns={'TP_mean': 'True alerts', 'FP_mean': 'False alerts', 'FN_mean': 'Missed alerts'}).plot.bar(ax=axes[1])
    axes[1].set(ylabel='Windows (mean across seeds; baseline deterministic)', title='Fixed risk threshold = 0.20')
    save_figure(fig, '02_risk_detection')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    zero_table[zero_table.model.isin(['B1', 'N', 'F', 'G'])].groupby(['model', 'subset']).mae.mean().unstack().plot.bar(ax=axes[0])
    axes[0].set(ylabel='MAE (mean across seeds)', title='Zero versus nonzero observed targets')
    stress[stress.model.isin(['N', 'F', 'G', 'G_plus'])].pivot(index='scenario', columns='model', values='delta_mae').plot.bar(ax=axes[1])
    axes[1].axhline(0, color='black', lw=1)
    axes[1].set(ylabel='Stress MAE - clean MAE (same seed 13)', title='Missing evidence: one stress seed only')
    save_figure(fig, '03_error_and_robustness')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, stratum in zip(axes, ['random', 'enriched']):
        z = or_table[or_table.stratum.eq(stratum) & or_table.subset.eq('all')].set_index('method')
        z[['precision', 'recall', 'f1']].plot.bar(ax=ax, ylim=(0, 1.12))
        for i, (_, row) in enumerate(z.iterrows()):
            if pd.isna(row.precision):
                ax.text(i - 0.17, 0.03, 'NA', ha='center', fontsize=8)
        ax.set(title=f'{stratum}: n={int(z.n.iloc[0])}, positives={int(z.positive_support.iloc[0])}', ylabel='Human-verified AI-assisted reference')
    save_figure(fig, '04_stars_OR_BERT')
    if len(eligible):
        fig, ax = plt.subplots(figsize=(9, 5))
        for category, z in eligible.groupby('category'):
            ax.scatter(z.mean_stars, z.hdi, s=np.clip(z.high_text_n, 30, 200), alpha=0.65, label=category)
        ax.set(xlabel='Mean stars in the same 90-day history', ylabel='HDI: automatic negative-aspect candidate share', title=f'Exploratory product snapshot: {snapshot_date.date()}, high-rated text n >= 30')
        ax.legend(fontsize=8)
        save_figure(fig, '05_hdi_snapshot')
    if len(chosen_pairs):
        fig, axes = plt.subplots(1, len(chosen_pairs), figsize=(5 * len(chosen_pairs), 4.5), squeeze=False)
        for i, r in enumerate(chosen_pairs.itertuples()):
            ax = axes[0, i]
            values = [r.high_hdi, r.low_hdi]
            ax.bar(['Higher HDI', 'Lower HDI'], values, color=['#bd5546', '#2675b7'])
            for j, (v, stars, n) in enumerate(zip(values, [r.high_product_stars, r.low_product_stars], [r.high_product_n, r.low_product_n])):
                ax.text(j, v + 0.015, f'{stars:.3f} stars\nn={n}', ha='center', fontsize=9)
            ax.set(ylim=(0, min(1.2, max(values) + 0.22)), ylabel='Automatic HDI', title=f'Pair {i + 1}: {r.category}')
        fig.suptitle('Exploratory largest HDI gaps; same category/date, star gap <= 0.05', y=1.04)
        save_figure(fig, '06_hdi_matched_products')
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        for product, z in timeline.groupby('product_id'):
            z = z.sort_values('t')
            label = f'Product {sorted(used).index(product) + 1}'
            axes[0].plot(z.t, z.hdi_supported, marker='o', label=label)
            axes[1].plot(z.t, z.high_text_n, marker='o', label=label)
        axes[0].set(ylabel='HDI (n >= 30 only)', title='Exploratory selected products; overlapping 90-day histories')
        axes[0].legend(fontsize=7, ncol=3)
        axes[1].axhline(30, color='grey', ls='--')
        axes[1].set(ylabel='High-rated text support', xlabel='Prediction date')
        save_figure(fig, '07_hdi_time_support')
    notes = ['POST-HOC SUPPLEMENTARY / EXPLORATORY ANALYSES. Main hypotheses are unchanged.', 'No training, model inference, threshold search, new model selection or feature regeneration.', 'All tables use existing frozen predictions; seed means are not prediction ensembles.', 'Bootstrap: 2000 paired product-cluster draws, fixed RNG 2026, marginal 95% intervals.', 'Intervals condition on fitted models; shared calendar shocks and all training uncertainty are not captured.', 'Multiple comparisons are exploratory and unadjusted; practical magnitude must accompany intervals.', 'AP means average precision, not trapezoidal PR-AUC. NA means undefined/not estimable, not zero.', 'Alert counts are per seed; mean counts in charts may be fractional. Never sum counts over seeds.', 'Risk threshold is fixed at 0.20. Positive support is a window count, not independent customer count.', 'Robustness covers three missing-evidence combinations, seed 13 only; no noise/conflict robustness claim.', 'Manual reference: human-verified AI-assisted, NOT independent blinded human labels. Uncertain excluded.', 'Random/enriched strata are separate. OR is a fixed post-hoc rule, not a newly tuned main model.', 'HDI retains the original definition. It measures automatic negative-aspect presence among high-rated texts.', 'Negative aspect does not establish overall dissatisfaction; mixed reviews may contain negative aspects.', 'HDI snapshot: latest primary test anchor; pairs same category/date; >=30 high-rated texts each; star gap <=0.05.', 'Three disjoint pairs with largest HDI gaps are illustrative extremes, not representative or causal evidence.', 'Ranking is descriptive within category; different order does not validate a superior product ranking.', 'HDI time windows overlap; apparent changes are not independent tests or established quality changes.', 'Review queue contains blank human fields. Suspicion is not fraud truth; visibility intent is not platform behavior.', 'PRIVATE_DO_NOT_PUBLISH includes review text. Do not upload it or unreviewed exports to a public repo.']
    if not len(chosen_pairs):
        notes.append('No product pair met the fixed conditions; support/date/star constraints were NOT relaxed.')
    (out / 'READ_ME.txt').write_text('\n'.join(notes), encoding='utf-8')
    provenance_inputs = [predictions_path, folder / 'run_manifest.json', folder / 'reduced_robustness_protocol.json', threshold_path, hdi_path, manual / 'final.csv', manual / 'mapping.csv', manual / 'calibration.csv']
    provenance = dict(status='completed supplementary analysis', seconds=time.perf_counter() - started, run_signature=run['signature'], sentiment_fingerprint=cache_meta['fingerprint'], frame_sha256=frame_hash, windows_sha256=window_hash, fixed_negative_threshold=threshold, fixed_risk_threshold=risk, bootstrap_repetitions=repetitions, bootstrap_seed=2026, hdi_snapshot_date=str(snapshot_date), min_high_text_n=30, max_star_gap=0.05, input_sha256={str(p.relative_to(root)): file_digest(p) for p in provenance_inputs}, signal_cache=signal_path.name, source_code=run['inputs']['code'], new_training=False, new_model_inference=False, existing_artifacts_modified=False, notes=notes)
    (out / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nSUPPLEMENTARY RESULTS — not replacements for the main experiment')
    for title, table in [('Event support', support), ('Clean seed means', summary), ('Paired product bootstrap', bootstrap), ('Same-seed robustness', stress), ('Fixed Stars OR BERT', or_table), ('Selected HDI pairs', chosen_pairs), ('Human review queue support', pd.DataFrame(queue_support))]:
        print('\n' + title)
        display(public_summary(table).round(5))
    print('\nOutput:', out)
    print(f'Total: {time.perf_counter() - started:.1f} s. PNG + vector PDF figures; CSV + HTML tables.')
    print('Human review queue:', private_output / 'human_review_queue.csv')
    print('Human review is pending. Do not publish raw review text.')
    print('Existing experiment results, configuration, caches and checkpoints were not changed.')
_bts_final_supplement()

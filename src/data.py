"""Local data validation, conservative temporal windows, and annotation exports."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MONTHS = dict(zip(
    ['ocak', 'şubat', 'mart', 'nisan', 'mayıs', 'haziran', 'temmuz',
     'ağustos', 'eylül', 'ekim', 'kasım', 'aralık'], range(1, 13)))


class ReviewRequired(RuntimeError):
    """Stop the affected stage; never choose an unapproved fallback."""


def require(condition, message):
    if not condition:
        raise ReviewRequired(message)


def load_config(path='config.json'):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    cfg = json.loads(path.read_text(encoding='utf-8'))
    return cfg


def private(cfg):
    return (ROOT / cfg['private_dir']).resolve()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   default=str, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def norm(text):
    text = unicodedata.normalize('NFC', str(text)).translate(str.maketrans({'I': 'ı', 'İ': 'i'})).lower()
    return ' '.join(re.findall(r'\w+', text, flags=re.UNICODE))


def text_id(text):
    # Cache identity preserves case/punctuation/emoji; normalization hash is separate.
    return hashlib.sha256(unicodedata.normalize('NFC', str(text)).encode('utf-8')).hexdigest()


def normalized_id(text):
    return hashlib.sha256(norm(text).encode('utf-8')).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def parse_date(value):
    s = str(value).strip()
    parts = norm(s).split()
    try:
        if len(parts) == 3 and parts[1] in MONTHS:
            return pd.Timestamp(year=int(parts[2]), month=MONTHS[parts[1]], day=int(parts[0]))
        if re.fullmatch(r'\d{4}-\d{2}-\d{2}', s):
            return pd.Timestamp(s)
    except (ValueError, OverflowError):
        pass
    return pd.NaT


def read_main(cfg):
    path = private(cfg) / cfg['main_csv']
    df = pd.read_csv(path, sep=cfg['main_separator'], dtype=str, keep_default_na=False)
    needed = {'product_url', 'date', 'point', 'comment', 'category'}
    require(needed <= set(df), f'Missing main columns: {needed - set(df)}')
    raw_count = len(df)
    exact_duplicates = int(df.duplicated().sum())
    df['date'] = df['date'].map(parse_date)
    df['point'] = pd.to_numeric(df['point'], errors='coerce')
    valid = df['point'].isin([1, 2, 3, 4, 5]) & df['date'].notna() & df.product_url.str.strip().ne('')
    audit = {'raw_rows': raw_count, 'exact_duplicate_rows_retained': exact_duplicates,
             'invalid_rows': int((~valid).sum()), 'empty_comments': int(df.comment.str.strip().eq('').sum()),
             'missing_by_field': {c: int(df[c].isna().sum() + df[c].astype(str).str.strip().eq('').sum()) for c in df},
             'source_sha256': file_digest(path), 'status': 'observed by user execution'}
    df = df.loc[valid].copy().sort_values(['product_url', 'date'], kind='stable').reset_index(drop=True)
    df['text_id'] = df.comment.map(text_id)
    audit['normalized_text_repetition_rows'] = int(df.comment.map(normalized_id).duplicated().sum())
    df['product_id'] = df.product_url.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:20])
    df['row_id'] = np.arange(len(df))
    audit.update(valid_rows=len(df), products=int(df.product_id.nunique()),
                 date_start=str(df.date.min()), date_end=str(df.date.max()),
                 low_rating_fraction=float(df.point.le(2).mean()) if len(df) else None,
                 categories=df.category.value_counts().to_dict(),
                 ratings=df.point.value_counts().to_dict())
    save_json(private(cfg) / 'audit/main.json', audit)
    df.groupby('product_id').agg(reviews=('row_id', 'size'), start=('date', 'min'),
                                 end=('date', 'max')).to_csv(private(cfg) / 'audit/products.csv')
    require(len(df) > 0, 'No valid main rows. Inspect audit; do not change data silently.')
    return df


def periods(cfg):
    result = {}
    previous_end = None
    for split in ['train', 'validation', 'test']:
        a, b = cfg['split_periods'][split]
        require(a and b, 'Set calendar split_periods after EDA; no random/automatic split.')
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        require(a < b and (previous_end is None or a >= previous_end), 'Invalid split periods.')
        result[split] = (a, b)
        previous_end = b
    require(cfg['anchor_start'], 'Set anchor_start after inspecting temporal support.')
    return result


def make_windows(df, cfg, smoke=False):
    bounds = periods(cfg)
    require(cfg['reviews']['retrospective_availability_limit_accepted'],
            'Review historical availability and coverage before windowing.')
    mode = cfg['coverage_mode']
    require(mode in ['retrospective_observed', 'documented'], 'Unknown coverage_mode; no automatic fallback.')
    coverage = None
    if mode == 'documented':
        require(cfg['coverage_csv'], 'documented mode needs a genuine coverage_csv.')
        coverage = pd.read_csv(private(cfg) / cfg['coverage_csv'])
        require({'product_id', 'start', 'end'} <= set(coverage), 'coverage.csv needs product_id,start,end.')
        require(not coverage.product_id.duplicated().any(), 'Duplicate coverage entries.')
        coverage = coverage.set_index('product_id')
    audit_dir = private(cfg) / ('audit/smoke' if smoke else 'audit')
    audit_dir.mkdir(parents=True, exist_ok=True)
    extent = df.groupby('product_id').agg(first_observed=('date', 'min'), last_observed=('date', 'max'),
                                          observed_reviews=('row_id', 'size'))
    extent['largest_observed_gap_days'] = df.groupby('product_id').date.apply(lambda s: float(s.sort_values().diff().dt.days.max()) if len(s)>1 else None)
    extent.to_csv(audit_dir/'observed_date_extents.csv')
    save_json(audit_dir/'observation_protocol.json', {
        'mode': mode, 'complete_observation_verified_by_code': False,
        'documented_interval_supplied': mode == 'documented',
        'interpretation': ('conditional retrospective snapshot evaluation; dates are observed review extent, not collection coverage'
                           if mode == 'retrospective_observed' else 'user-documented observation interval'),
        'limitations': ['review publication/availability timestamps unknown', 'unobserved/deleted/omitted reviews unknown',
                        'no-review period is not proof of no activity', 'product extent and future-volume filters induce selection bias'],
        'bounds_rule': 'entire input+target inside product observed extent [first_review,last_review+1day)' if mode == 'retrospective_observed' else 'documented [start,end)'
    })
    rows = []
    history = pd.Timedelta(days=cfg['history_days'])
    horizon = pd.Timedelta(days=cfg['horizon_days'])
    for product, group in df.groupby('product_id', sort=False):
        if mode == 'documented':
            require(product in coverage.index, f'Missing documented coverage for {product}.')
            ca, cb = pd.Timestamp(coverage.loc[product, 'start']), pd.Timestamp(coverage.loc[product, 'end'])
            require(pd.notna(ca) and pd.notna(cb) and ca < cb, f'Invalid documented dates for {product}.')
        else:
            # Observed timestamp extent only. Adding one day converts a recorded
            # final day to an exclusive boundary; it invents no extra review/day.
            ca, cb = group.date.min(), group.date.max()+pd.Timedelta(days=1)
        for t in pd.date_range(cfg['anchor_start'], bounds['test'][1], freq=f"{cfg['stride_days']}D"):
            split = next((s for s, (a, b) in bounds.items() if t-history >= a and t+horizon <= b), None)
            if split is None or t-history < ca or t+horizon > cb:
                continue
            past = group[(group.date >= t-history) & (group.date < t)]
            future = group[(group.date >= t) & (group.date < t+horizon)]
            if len(past) < cfg['min_history']:
                continue
            rows.append({'product_id': product, 't': t, 'split': split,
                         'history_ids': past.index.to_numpy(), 'future_n': len(future),
                         'observation_protocol': mode,
                         'target': float(future.point.le(2).mean()) if len(future) else np.nan,
                         'primary': len(future) >= cfg['min_future']})
    windows = pd.DataFrame(rows)
    require(len(windows), 'No eligible windows. Stop and request a feasibility decision.')
    summary = windows.groupby('split').agg(windows=('primary', 'size'), primary=('primary', 'sum'),
                                           products=('product_id', 'nunique'),
                                           no_future_reviews=('future_n', lambda x: int(x.eq(0).sum())),
                                           sparse_observed_future=('future_n', lambda x: int(((x>0)&(x<cfg['min_future'])).sum())))
    summary.to_csv(audit_dir / 'window_support.csv')
    windows.drop(columns='history_ids').to_csv(audit_dir / 'windows.csv', index=False)
    for s in bounds:
        subset = windows[(windows.split == s) & windows.primary]
        min_windows = cfg['smoke']['min_windows_per_split'] if smoke else cfg['min_windows_per_split']
        min_products = 1 if smoke else cfg['min_products_per_split']
        require(len(subset) >= min_windows and subset.product_id.nunique() >= min_products,
                f'Insufficient {s} support. Inspect audit/window_support.csv; approval required.')
        if not smoke:
            require(subset.target.nunique() > 1, f'No target variation in {s}.')
    # Different split input+target intervals must not overlap by construction.
    return windows.reset_index(drop=True)


def select_smoke_windows(df, windows, cfg):
    """Deterministic category/time round-robin, never selected by target/error.

    Histories are kept intact; a window over budget is skipped, not subsampled.
    This diagnostic is stratified where available, not a representative estimate.
    """
    active = windows[windows.primary].copy()
    active['category'] = active.history_ids.map(lambda ids: df.loc[ids[0], 'category'])
    selected, seen = [], set()
    budget = cfg['smoke']['max_unique_texts']
    for split in ['train', 'validation', 'test']:
        g = active[active.split.eq(split)].sort_values(['t', 'product_id']).copy()
        g['time_bin'] = np.minimum((g.t.rank(method='dense', pct=True)*3).astype(int), 2)
        g['within_stratum'] = g.groupby(['category', 'time_bin']).cumcount()
        category_order = {category: i for i, category in enumerate(sorted(g.category.unique()))}
        # Stagger the first time stratum across categories, rather than filling
        # the budget with only the earliest dates or only the first category.
        g['rotation'] = (g.time_bin-g.category.map(category_order) % 3) % 3
        g = g.sort_values(['within_stratum', 'rotation', 'category', 't', 'product_id'])
        count = 0
        for idx, row in g.iterrows():
            if len(row.history_ids) > cfg['smoke']['max_reviews_per_window']:
                continue
            keys = set(df.loc[row.history_ids, 'text_id'])
            if len(seen | keys) > budget:
                continue
            selected.append(idx); seen.update(keys); count += 1
            if count >= cfg['smoke']['windows_per_split']:
                break
        require(count >= cfg['smoke']['min_windows_per_split'],
                f'Smoke {split} has too few intact windows within text budget; inspect support and request budget decision.')
    result = active.loc[selected].copy()
    out = private(cfg)/'smoke'
    out.mkdir(parents=True, exist_ok=True)
    result.drop(columns='history_ids').to_csv(out/'selection.csv', index=False)
    save_json(out/'scope.json', {'diagnostic_only': True, 'unique_history_texts': len(seen),
                                 'max_unique_texts': budget, 'selected_windows': len(result),
                                 'selection': 'category/time round-robin, no target-value selection',
                                 'auxiliary_signals': 'selected histories only; cross-product/burst context differs from full',
                                 'full_main_scope_unchanged': True})
    return result


def annotation_sample_signature(df, cfg):
    return hashlib.sha256(pd.util.hash_pandas_object(
        df[['text_id', 'date', 'point']], index=True).to_numpy().tobytes() +
        json.dumps({'manual': cfg['manual'], 'periods': cfg['split_periods'], 'seeds': cfg['seeds']}, sort_keys=True).encode()).hexdigest()


def annotation_sample(df, cfg):
    """200 unique texts by default; no stars, machine labels or stratum in annotator files."""
    from .features import rule_signals
    p = private(cfg) / 'manual'
    p.mkdir(parents=True, exist_ok=True)
    require(not (p / 'mapping.csv').exists(), 'Annotation sample exists; do not overwrite user labels.')
    unique = df[df.comment.str.strip().ne('')].copy()
    unique['normalized_id'] = unique.comment.map(normalized_id)
    unique = unique.drop_duplicates('normalized_id')
    n = cfg['manual']['total']
    random_n = cfg['manual']['random']
    require(150 <= n <= 200 and 0 < random_n < n, 'Manual budget must remain 150–200.')
    require(len(unique) >= n, 'Insufficient unique texts for manual sampling.')
    rng = np.random.default_rng(cfg['seeds'][0])
    bounds = periods(cfg)
    # Human calibration cannot look at future validation/test texts/labels.
    selected = []
    used = set()
    fraction = cfg['manual']['calibration_fraction']
    for partition, (start, end) in [('calibration', bounds['train']), ('final', bounds['test'])]:
        pool = unique[(unique.date >= start) & (unique.date < end) & ~unique.normalized_id.isin(used)].copy()
        random_count = round(random_n*fraction) if partition == 'calibration' else random_n-round(random_n*fraction)
        enriched_count = round((n-random_n)*fraction) if partition == 'calibration' else (n-random_n)-round((n-random_n)*fraction)
        require(len(pool) >= random_count+enriched_count, f'Insufficient {partition} calendar support for manual sample.')
        random_rows = pool.sample(n=random_count, random_state=cfg['seeds'][0]).copy()
        random_rows['stratum'] = 'random'
        remaining = pool[~pool.normalized_id.isin(random_rows.normalized_id)]
        candidates = remaining[remaining.apply(
            lambda r: (r.point >= 4 and rule_signals(r.comment)['negative_cue']) or
                      (r.point <= 2 and bool(re.search(r'\b(güzel|harika|memnun)\b', norm(r.comment)))), axis=1)]
        require(len(candidates) >= enriched_count, f'Insufficient {partition} enrichment candidates; request sampling decision.')
        enriched = candidates.sample(n=enriched_count, random_state=cfg['seeds'][1]).copy()
        enriched['stratum'] = 'enriched'
        group = pd.concat([random_rows, enriched])
        group['partition'] = partition
        selected.append(group)
        used.update(group.normalized_id)
    all_rows = pd.concat(selected).reset_index(drop=True)
    all_rows['annotation_id'] = [f'A{i:04d}' for i in rng.permutation(n)]
    all_rows[['annotation_id', 'text_id', 'normalized_id', 'date', 'point', 'stratum', 'partition']].to_csv(p / 'mapping.csv', index=False)
    # Keep mapping private and hidden from the annotator; files reveal no sampling stratum.
    for partition, group in all_rows.groupby('partition'):
        out = group[['annotation_id', 'comment']].rename(columns={'comment': 'text'}).sort_values('annotation_id')
        for col in ['negative_present', 'positive_present', 'product_negative', 'service_negative',
                    'mixed', 'neutral', 'visibility_explicit', 'uncertain', 'notes']:
            out[col] = ''
        out.to_csv(p / f'{partition}.csv', index=False)
    save_json(p/'sample_spec.json', {'signature': annotation_sample_signature(df, cfg),
                                    'mapping_sha256': file_digest(p/'mapping.csv'),
                                    'main_source_sha256': file_digest(private(cfg)/cfg['main_csv']),
                                    'config_spec': {'manual':cfg['manual'], 'periods':cfg['split_periods'], 'seeds':cfg['seeds']}})
    return all_rows[['annotation_id', 'stratum', 'partition']].groupby(['stratum', 'partition']).size()

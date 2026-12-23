# Fixed-threshold supplementary comparison.
import json
import sqlite3
import hashlib
from contextlib import closing
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from src.data import text_id
root = Path(PRIVATE)
manual = root / 'manual'
labels = pd.read_csv(manual / 'final.csv', keep_default_na=False)
mapping_all = pd.read_csv(manual / 'mapping.csv')
mapping_final = mapping_all[mapping_all.partition.eq('final')].copy()
assert len(labels) == len(mapping_final) == 120, 'Expected 120 final examples; the sample was not changed.'
assert labels.annotation_id.is_unique
assert mapping_final.annotation_id.is_unique
assert set(labels.annotation_id) == set(mapping_final.annotation_id)
assert not set(mapping_final.text_id) & set(mapping_all.loc[mapping_all.partition.eq('calibration'), 'text_id'])
g = mapping_final.merge(labels, on='annotation_id', validate='one_to_one')
assert (g.text.map(text_id) == g.text_id).all(), 'Text and label identity mismatch.'
for column in ['negative_present', 'uncertain']:
    assert g[column].astype(str).isin(['0', '1']).all(), f'Invalid or missing label: {column}'
    g[column] = g[column].astype(int)
g['point'] = pd.to_numeric(g.point, errors='raise')
assert g.point.isin([1, 2, 3, 4, 5]).all()
assert set(g.stratum) <= {'random', 'enriched'}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
threshold_file = root / 'sentiment/thresholds_bert.json'
frozen = json.loads(threshold_file.read_text())
assert frozen['calibration_sha256'] == sha(manual / 'calibration.csv'), 'Calibration file changed.'
threshold = float(frozen['thresholds'][0])
meta = json.loads((root / 'sentiment/cache_bert_manifest.json').read_text())
run = json.loads((root / 'forecast/run_manifest.json').read_text())
assert run['inputs']['sentiment'] == meta['fingerprint'], 'Forecast and score checkpoint identities differ.'
assert run['inputs']['threshold'] == sha(threshold_file), 'The frozen forecast threshold changed.'
ids = g.text_id.unique().tolist()
query = 'SELECT text_id, negative AS negative_score FROM scores WHERE fingerprint=? AND text_id IN (' + ','.join(('?' for _ in ids)) + ')'
db = root / 'sentiment/cache_bert.sqlite'
with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)) as con:
    scores = pd.read_sql_query(query, con, params=[meta['fingerprint'], *ids])
assert scores.text_id.is_unique
assert set(scores.text_id) == set(ids), 'Final sample cached scores are incomplete.'
g = g.merge(scores, on='text_id', validate='one_to_one')
assert np.isfinite(g.negative_score).all()
assert g.negative_score.between(0, 1).all()
g['star_prediction'] = g.point.le(2).astype(int)
g['bert_prediction'] = g.negative_score.ge(threshold).astype(int)
rows, counts, matrices = ([], [], {})
for stratum in ['random', 'enriched']:
    for subset in ['all', 'high_4_5']:
        original = g[g.stratum.eq(stratum)]
        if subset == 'high_4_5':
            original = original[original.point.ge(4)]
        z = original[original.uncertain.eq(0)]
        y = z.negative_present.to_numpy()
        counts.append({'stratum': stratum, 'subset': subset, 'n_evaluated': len(z), 'uncertain_excluded': int(original.uncertain.sum()), 'true_complaints': int((y == 1).sum()), 'star_missed_complaints': int(((y == 1) & z.star_prediction.eq(0)).sum()), 'star_missed_BERT_recovered': int(((y == 1) & z.star_prediction.eq(0) & z.bert_prediction.eq(1)).sum()), 'high_4_5_BERT_true_complaints_detected': int(((y == 1) & z.point.ge(4) & z.bert_prediction.eq(1)).sum())})
        for method, column in [('Stars_1_2', 'star_prediction'), ('BERT_frozen_threshold', 'bert_prediction')]:
            p = z[column].to_numpy()
            tn = int(((y == 0) & (p == 0)).sum())
            fp = int(((y == 0) & (p == 1)).sum())
            fn = int(((y == 1) & (p == 0)).sum())
            tp = int(((y == 1) & (p == 1)).sum())
            precision = tp / (tp + fp) if tp + fp else np.nan
            recall = tp / (tp + fn) if tp + fn else np.nan
            denominator = 2 * tp + fp + fn
            f1 = 2 * tp / denominator if denominator else np.nan
            reasons = []
            if not tp + fp:
                reasons.append('precision undefined: no predicted complaints')
            if not tp + fn:
                reasons.append('recall undefined: no positive reference labels')
            if not denominator:
                reasons.append('F1 undefined: denominator zero')
            if not len(z):
                reasons.append('empty evaluation subset')
            rows.append({'stratum': stratum, 'subset': subset, 'method': method, 'n_evaluated': len(z), 'uncertain_excluded': int(original.uncertain.sum()), 'positive_support': tp + fn, 'negative_support': tn + fp, 'precision': precision, 'recall': recall, 'f1': f1, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp, 'undefined_reason': '; '.join(reasons)})
            matrices[stratum, subset, method] = np.array([[tn, fp], [fn, tp]])
comparison = pd.DataFrame(rows)
complaint_counts = pd.DataFrame(counts)
display(comparison.round(4))
display(complaint_counts)
print('Reference: human-verified AI-assisted labels.')
print('These are not independently blinded human annotations.')
print('The target is negative-aspect presence, not the overall polarity of a mixed review.')
print('Star-missed examples can include three-star reviews; high-rated examples are reported separately.')
print('Random and enriched strata are not pooled for prevalence estimates.')
print('NA denotes undefined metrics. With positive reference cases, no positive predictions can yield recall and F1 equal to zero.')
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
for i, stratum in enumerate(['random', 'enriched']):
    for j, subset in enumerate(['all', 'high_4_5']):
        ax = axes[i, j]
        for offset, method, color in [(-0.18, 'Stars_1_2', '#d88c23'), (0.18, 'BERT_frozen_threshold', '#2675b7')]:
            row = comparison.query('stratum == @stratum and subset == @subset and method == @method').iloc[0]
            values = row[['precision', 'recall', 'f1']].to_numpy(dtype=float)
            x = np.arange(3) + offset
            ax.bar(x, values, width=0.34, label=method, color=color)
            for xx, value in zip(x, values):
                if np.isnan(value):
                    ax.text(xx, 0.03, 'NA', ha='center', rotation=90)
        n = int(complaint_counts.query('stratum == @stratum and subset == @subset').n_evaluated.iloc[0])
        ax.set(title=f'{stratum} / {subset} — n={n}', ylim=(0, 1.13), xticks=range(3), xticklabels=['Precision', 'Recall', 'F1'])
        ax.legend(fontsize=7)
fig.tight_layout()
fig_cm, axes = plt.subplots(4, 2, figsize=(9, 13))
groups = [(s, t) for s in ['random', 'enriched'] for t in ['all', 'high_4_5']]
methods = ['Stars_1_2', 'BERT_frozen_threshold']
for r, (stratum, subset) in enumerate(groups):
    vmax = max(1, *(matrices[stratum, subset, m].max() for m in methods))
    for c, method in enumerate(methods):
        ax = axes[r, c]
        cm = matrices[stratum, subset, method]
        ax.imshow(cm, cmap='Blues', vmin=0, vmax=vmax)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, str(cm[a, b]), ha='center', va='center')
        ax.set(title=f'{stratum}/{subset} — {method}', xlabel='Prediction', ylabel='Reference', xticks=[0, 1], yticks=[0, 1])
fig_cm.tight_layout()
out = root / 'supplementary_analysis' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out.mkdir(parents=True, exist_ok=False)
comparison.to_csv(out / 'comparison.csv', index=False)
complaint_counts.to_csv(out / 'complaint_counts.csv', index=False)
fig.savefig(out / 'comparison.png', dpi=160)
fig_cm.savefig(out / 'confusion_matrices.png', dpi=160)
(out / 'provenance.json').write_text(json.dumps({'analysis': 'post-hoc supplementary analysis; not a preregistered main experiment', 'reference_labels': 'human-verified AI-assisted; NOT independently blinded human labels', 'negative_threshold': threshold, 'new_threshold_selection': False, 'new_bert_inference': False, 'cache_fingerprint': meta['fingerprint'], 'input_sha256': {name: sha(manual / name) for name in ['final.csv', 'mapping.csv', 'calibration.csv']}, 'uncertain_policy': 'excluded with explicit counts', 'strata_pooled': False}, ensure_ascii=False, indent=2))
plt.show()
print('New supplementary output directory:', out)
print('Existing main experiment files were not changed.')

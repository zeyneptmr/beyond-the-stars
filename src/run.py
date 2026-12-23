"""Explicit user-run stages. Importing this module starts no pipeline."""
import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (ROOT, ReviewRequired, load_config, private, read_main, make_windows,
                   annotation_sample, save_json, require)


def fetch_absa(cfg):
    """Only this explicit command accesses the ABSA dataset remotely."""
    from datasets import load_dataset
    require(cfg['absa_revision'], 'Set immutable absa_revision before downloading.')
    folder = private(cfg)/cfg['absa_dir']
    from .data import file_digest
    marker = folder/'source.json'
    if marker.exists():
        source = json.loads(marker.read_text())
        require(source['revision'] == cfg['absa_revision'] and 'files' in source, 'Existing ABSA source identity is incompatible.')
        require(all((folder/name).exists() and file_digest(folder/name) == digest for name, digest in source['files'].items()),
                'Existing ABSA files changed or incomplete; inspect before replacing.')
        return
    partial = folder/'download_partial.json'
    if folder.exists():
        require(partial.exists() and json.loads(partial.read_text())['revision'] == cfg['absa_revision'],
                'Unverified existing ABSA directory; do not overwrite it.')
    folder.mkdir(parents=True, exist_ok=True)
    save_json(partial, {'revision': cfg['absa_revision']})
    dataset = load_dataset('ytu-ce-cosmos/absa-tr', revision=cfg['absa_revision'])
    require({'train', 'validation', 'test'} <= set(dataset), 'Unexpected source splits.')
    for split in ['train', 'validation', 'test']:
        completed = folder/f'{split}.jsonl'
        if not completed.exists():
            temporary = folder/f'{split}.jsonl.tmp'
            dataset[split].to_json(temporary, force_ascii=False)
            temporary.replace(completed)
    save_json(folder/'source.json', {'dataset': 'ytu-ce-cosmos/absa-tr',
                                   'revision': cfg['absa_revision'], 'license_card': 'CC BY-SA 4.0',
                                   'files': {f'{s}.jsonl': file_digest(folder/f'{s}.jsonl') for s in ['train', 'validation', 'test']}})


def demo(cfg, missing=False):
    """Observed product history -> stored forecast head. No target information is read."""
    import joblib
    import torch
    from .evaluate import make_signals, variant_arrays
    from .models import Fusion, predict
    folder = private(cfg)/'forecast'
    require((folder/'complete.json').exists(), 'Run full evaluation before demo.')
    df = read_main(cfg)
    # The demo uses a saved historical input definition, without reading future labels.
    spec = json.loads((private(cfg)/'demo.json').read_text())
    t = pd.Timestamp(spec['prediction_date'])
    past = df[(df.product_id == spec['product_id']) & (df.date < t) &
              (df.date >= t-pd.Timedelta(days=cfg['history_days']))]
    require(len(past) >= cfg['min_history'], 'Demo history is insufficient; abstaining.')
    require((past.date < t).all(), 'Demo uses future evidence.')
    windows = pd.DataFrame([{'product_id': spec['product_id'], 't': t, 'history_ids': past.index.to_numpy()}])
    # Truncate all products at prediction date before calculating causal auxiliary signals.
    observed = df[df.date < t].copy()
    signals = make_signals(observed, cfg)
    features = joblib.load(folder/'features.joblib')
    a = features.transform(observed, windows, signals)
    if missing:
        a['mask'][:, 1] = 0; a['numeric'][:] = 0; a['cross'][:] = 0
    seed = cfg['seeds'][0]
    meta = json.loads((folder/f'G_{seed}.json').read_text())
    a = variant_arrays(a, meta['cross_columns'])
    model = Fusion(a['text'].shape[1], a['numeric'].shape[1], a['cross'].shape[1], cfg, meta['mode'])
    model.load_state_dict(torch.load(folder/f'G_{seed}.pt', map_location='cpu', weights_only=True))
    result = {'prediction': float(predict(model, a)[0]), 'history_reviews': len(past),
              'missing_numeric': missing, 'interpretation': 'forecast low-rating share; not confirmed quality defect',
              'negative_aspect_score_mean': float(signals.loc[past.index, 'negative_score'].mean()),
              'visibility_candidates': int(signals.loc[past.index, 'visibility'].sum())}
    save_json(private(cfg)/f'demo_{"missing" if missing else "typical"}.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['fetch-absa', 'inspect', 'aux-audit', 'sample-manual',
                                         'train-sentiment', 'score', 'score-plan', 'calibrate', 'manual-final',
                                         'windows', 'smoke', 'full', 'analysis', 'figures', 'demo'])
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--backend', choices=['bert', 'lr'], default='bert')
    parser.add_argument('--missing-numeric', action='store_true')
    parser.add_argument('--resume-bert', action='store_true', help='Explicit epoch-boundary resume of a matching trusted BERT checkpoint.')
    parser.add_argument('--reduced-robustness', action='store_true', help='Three fixed missing-evidence combinations; full clean matrix is unchanged. Use a separate new run.')
    parser.add_argument('--scope', choices=['all', 'manual'], default='all', help='Sentiment scoring scope, never alters full experiment eligibility.')
    parser.add_argument('--max-new-texts', type=int, help='Commit only this many NEW scores; rerun to continue. Full requires complete cache.')
    args = parser.parse_args()
    cfg = load_config(args.config)
    from .evaluate import resource_measurement
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    log = private(cfg)/f'resources/{args.stage}_{args.backend}_{stamp}.json'
    with resource_measurement(log, args.stage):
        if args.stage == 'fetch-absa':
            fetch_absa(cfg); return
        if args.stage == 'figures':
            from .evaluate import figures
            print(figures(cfg)); return
        if args.stage == 'demo':
            print(demo(cfg, args.missing_numeric)); return
        df = read_main(cfg)
        if args.stage == 'inspect':
            print(f"Inspect {private(cfg)/'audit'}; coverage and split dates require documented decisions.")
        elif args.stage == 'aux-audit':
            from .sentiment import load_absa, overlap_audit
            overlap_audit(load_absa(cfg, enforce=False), df, cfg)
            print('Read audit/absa_counts.csv, overlap_candidates.csv and overlap_summary.json before training.')
        elif args.stage == 'sample-manual':
            print(annotation_sample(df, cfg))
        elif args.stage == 'train-sentiment':
            from .sentiment import train_sentiment
            print(train_sentiment(cfg, df, resume=args.resume_bert))
        elif args.stage in ['score', 'score-plan']:
            from .sentiment import cache_scores
            if args.scope == 'manual':
                mapping = pd.read_csv(private(cfg)/'manual/mapping.csv')
                df = df[df.text_id.isin(mapping.text_id)]
            result = cache_scores(cfg, df, args.backend, max_new_texts=args.max_new_texts,
                                  plan_only=args.stage == 'score-plan')
            print(result if args.stage == 'score-plan' else f'Cached {len(result)} total texts; inspect sentiment/progress_{args.backend}.json for remaining requested scope.')
        elif args.stage in ['calibrate', 'manual-final']:
            from .sentiment import manual_evaluation
            print(manual_evaluation(cfg, final=args.stage == 'manual-final'))
        else:
            windows = make_windows(df, cfg, smoke=args.stage == 'smoke')
            if args.stage == 'windows':
                print(windows.groupby('split').primary.agg(['count', 'sum']))
            elif args.stage == 'analysis':
                from .evaluate import descriptive_outputs
                descriptive_outputs(df, windows, cfg)
            else:
                from .evaluate import full_evaluation
                print(full_evaluation(df, windows, cfg, smoke=args.stage == 'smoke',
                                      robustness='reduced' if args.reduced_robustness else 'original'))


if __name__ == '__main__':
    try:
        main()
    except ReviewRequired as error:
        raise SystemExit(f'REVIEW REQUIRED — affected stage stopped: {error}') from error

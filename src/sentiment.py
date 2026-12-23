"""AI-supervised aspect-presence learning, human calibration and resumable scoring.

Two independent targets: any negative aspect, any positive aspect. Mixed is [1,1],
not a forced negative/positive document label. No ratings are training inputs.
"""
import copy
import hashlib
import json
import sqlite3
import time
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support, brier_score_loss
from sklearn.multioutput import MultiOutputClassifier
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import norm, text_id, normalized_id, file_digest, private, require, save_json, ReviewRequired


def load_absa(cfg, enforce=True):
    require(cfg['absa_revision'] and cfg['model_revision'] and cfg['main_revision'],
            'Record immutable ABSA/BERT/main source revisions before training.')
    if enforce:
        for key in ['absa_content_reviewed', 'ai_annotation_and_unknown_star_exposure_accepted', 'licenses_reviewed']:
            require(cfg['reviews'][key], f'Training gate: review and acknowledge {key}.')
    parts = []
    for split in ['train', 'validation', 'test']:
        path = private(cfg) / cfg['absa_dir'] / f'{split}.jsonl'
        data = pd.read_json(path, lines=True)
        require({'pool_id', 'domain', 'text', 'aspects', 'flags'} <= set(data), f'Unexpected ABSA schema: {split}')
        data = data[data.domain.eq('ecommerce')].copy()
        require(len(data), f'No ecommerce data in {split}; no domain fallback.')
        rows = []
        for r in data.itertuples():
            require(isinstance(r.aspects, list), 'aspects must be a list of dictionaries.')
            polarities = set()
            sources = set()
            for aspect in r.aspects:
                require(isinstance(aspect, dict) and {'polarity', 'source', 'aspect'} <= set(aspect), 'Invalid aspect schema.')
                require(aspect['polarity'] in {'positive', 'negative', 'neutral'}, 'Unknown polarity; review mapping.')
                polarities.add(aspect['polarity']); sources.add(aspect['source'])
            # Unannotated does not establish neutral; preserve in audit but do not train.
            rows.append({'pool_id': r.pool_id, 'text': str(r.text), 'text_id': text_id(r.text),
                         'normalized_id': normalized_id(r.text),
                         'negative': int('negative' in polarities), 'positive': int('positive' in polarities),
                         'mixed': {'negative', 'positive'} <= polarities, 'annotated': bool(polarities),
                         'source': '|'.join(sorted(sources)), 'split': split})
        parts.append(pd.DataFrame(rows))
    all_data = pd.concat(parts, ignore_index=True)
    audit = all_data.groupby(['split', 'source', 'negative', 'positive', 'annotated']).size().rename('n').reset_index()
    folder = private(cfg) / 'audit'
    folder.mkdir(parents=True, exist_ok=True)
    audit.to_csv(folder / 'absa_counts.csv', index=False)
    save_json(folder / 'absa_files.json', {s: file_digest(private(cfg)/cfg['absa_dir']/f'{s}.jsonl')
                                          for s in ['train', 'validation', 'test']})
    return all_data


def overlap_audit(aux, main, cfg):
    """Conservative exclusion of auxiliary texts matching any main text.

    Near candidates share one of three least-common tokens. Candidate overflow and
    short non-exact texts remain visible in the audit and require reviewer acceptance.
    This blocking is not an exhaustive paraphrase detector.
    """
    signature = overlap_signature(aux, main, cfg)
    # Use normalized identities for deduplication, raw identities only for model caches.
    aux = aux.copy()
    aux['raw_text_id'] = aux.text_id
    aux['text_id'] = aux.normalized_id
    main = main.copy()
    main['text_id'] = main.comment.map(normalized_id)
    main_texts = main[['text_id', 'comment']].drop_duplicates('text_id')
    aux_texts = aux[['text_id', 'text']].drop_duplicates('text_id')
    targets = dict(zip(main_texts.text_id, main_texts.comment.map(norm)))
    # Include auxiliary texts to find near duplicates crossing official splits too.
    targets.update(dict(zip(aux_texts.text_id, aux_texts.text.map(norm))))
    inverted = defaultdict(list)
    for key, text in targets.items():
        for token in set(text.split()):
            if len(token) >= 3:
                inverted[token].append(key)
    exact_main = set(main_texts.text_id)
    excluded = set(aux.loc[aux.text_id.isin(exact_main), 'text_id'])
    records = []
    cap = cfg['overlap']['max_candidates']
    for r in aux_texts.itertuples():
        s = norm(r.text)
        tokens = sorted({t for t in s.split() if len(t) >= 3}, key=lambda t: len(inverted[t]))[:3]
        candidates = set()
        for token in tokens:
            if len(inverted[token]) > cap:
                records.append({'aux_id': r.text_id, 'other_id': '', 'kind': 'common_token_unresolved', 'similarity': None})
                continue
            candidates.update(inverted[token])
        if len(candidates) > cap:
            records.append({'aux_id': r.text_id, 'other_id': '', 'kind': 'overflow_unresolved', 'similarity': None})
            continue
        if len(s.split()) < cfg['overlap']['min_tokens']:
            records.append({'aux_id': r.text_id, 'other_id': '', 'kind': 'short_text_exact_only', 'similarity': None})
        if r.text_id in exact_main:
            records.append({'aux_id': r.text_id, 'other_id': r.text_id, 'kind': 'exact_main', 'similarity': 1.})
        for other in sorted(candidates - {r.text_id}):
            similarity = SequenceMatcher(None, s, targets[other], autojunk=False).ratio()
            if similarity >= cfg['overlap']['similarity']:
                kind = 'near_main' if other in exact_main else 'near_aux'
                records.append({'aux_id': r.text_id, 'other_id': other, 'kind': kind, 'similarity': similarity})
                if kind == 'near_main':
                    excluded.add(r.text_id)
    report = pd.DataFrame(records, columns=['aux_id', 'other_id', 'kind', 'similarity'])
    report.to_csv(private(cfg) / 'audit/overlap_candidates.csv', index=False)
    # Remove both sides of cross-split near matches; preserve official split identity.
    split_map = aux.groupby('text_id').split.agg(set).to_dict()
    for r in report[report.kind.eq('near_aux')].itertuples():
        if split_map[r.aux_id] != split_map[r.other_id] or len(split_map[r.aux_id]) > 1:
            excluded.update([r.aux_id, r.other_id])
    for key, group in aux.groupby('text_id'):
        require(len(group[['negative', 'positive']].drop_duplicates()) == 1,
                f'Contradictory ABSA labels for hash {key}; inspect and approve resolution.')
        if group.split.nunique() > 1:
            excluded.add(key)
    clean = aux[~aux.text_id.isin(excluded) & aux.annotated & aux.text.str.strip().ne('')].copy()
    clean = clean.drop_duplicates(['split', 'text_id'])
    clean['text_id'] = clean.raw_text_id
    clean.to_json(private(cfg) / 'audit/absa_clean.jsonl', orient='records', lines=True, force_ascii=False)
    save_json(private(cfg) / 'audit/overlap_summary.json', {
        'excluded_aux_texts': len(excluded), 'remaining': clean.groupby('split').size().to_dict(),
        'limitations': 'token-blocked near search; no exhaustive paraphrase detection; inspect unresolved candidates',
        'main_scope_reduced': False})
    for s in ['train', 'validation', 'test']:
        g = clean[clean.split.eq(s)]
        require(len(g) >= 20 and all(g[c].nunique() == 2 for c in ['negative', 'positive']),
                f'Insufficient ecommerce support/classes after overlap exclusion in {s}.')
    save_json(private(cfg)/'audit/overlap_inputs.json', {
        'signature': signature, 'clean_sha256': file_digest(private(cfg)/'audit/absa_clean.jsonl')})
    return clean


def sentiment_data(cfg, main):
    aux = load_absa(cfg)
    receipt = private(cfg)/'audit/overlap_inputs.json'
    signature = overlap_signature(aux, main, cfg)
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        require(saved['signature'] == signature, 'Overlap inputs changed; inspect a new aux-audit and review again.')
        clean_path = private(cfg)/'audit/absa_clean.jsonl'
        require(file_digest(clean_path) == saved['clean_sha256'], 'Audited clean auxiliary file changed.')
        clean = pd.read_json(clean_path, lines=True)
    else:
        clean = overlap_audit(aux, main, cfg)
    require(cfg['reviews']['overlap_candidates_reviewed'],
            'Inspect audit/overlap* and absa_counts, then acknowledge overlap_candidates_reviewed.')
    return {s: clean[clean.split.eq(s)].reset_index(drop=True) for s in ['train', 'validation', 'test']}


def overlap_signature(aux, main, cfg):
    digest = hashlib.sha256()
    digest.update(aux.to_json(orient='records', force_ascii=False).encode())
    digest.update(pd.util.hash_pandas_object(main[['text_id']], index=True).to_numpy().tobytes())
    digest.update(json.dumps(cfg['overlap'], sort_keys=True).encode())
    # An overlap code change invalidates the receipt.
    import inspect
    digest.update(inspect.getsource(overlap_audit).encode())
    return digest.hexdigest()


def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def binary_metrics(y, prob, thresholds=(0.5, 0.5)):
    out = {}
    for i, name in enumerate(['negative', 'positive']):
        pred = prob[:, i] >= thresholds[i]
        p, r, f, _ = precision_recall_fscore_support(y[:, i], pred, average='binary', zero_division=0)
        out[name] = {'precision': float(p), 'recall': float(r), 'f1': float(f),
                     'brier': float(brier_score_loss(y[:, i], prob[:, i])), 'n': len(y)}
    out['mixed_f1'] = float(f1_score((y[:, 0] == 1) & (y[:, 1] == 1),
                                    (prob[:, 0] >= thresholds[0]) & (prob[:, 1] >= thresholds[1]), zero_division=0))
    return out


def bert_predict(model, tokenizer, texts, cfg):
    model.eval()
    output = []
    dev = next(model.parameters()).device
    batch = cfg['sentiment']['inference_batch_size']
    with torch.inference_mode():
        for start in range(0, len(texts), batch):
            inputs = tokenizer(list(texts[start:start+batch]), padding=True, truncation=True,
                               max_length=cfg['sentiment']['max_length'], return_tensors='pt').to(dev)
            output.append(model(**inputs).logits.sigmoid().cpu().numpy())
    return np.concatenate(output) if output else np.empty((0, 2))


def train_sentiment(cfg, main, backend='both', resume=False):
    """Separate LR/BERT stages, completed-artifact reuse, epoch-boundary BERT resume.

    Only local checkpoints created by this code may be resumed. An interrupted
    epoch is repeated; completed epochs are not. No protocol settings are changed.
    """
    require(backend in ['lr', 'bert', 'both'], 'Unknown sentiment backend.')
    data = sentiment_data(cfg, main)
    folder = private(cfg) / 'sentiment'
    folder.mkdir(parents=True, exist_ok=True)
    spec = {'settings': {k: v for k, v in cfg['sentiment'].items() if k != 'inference_batch_size'},
            'model': cfg['model_name'], 'revision': cfg['model_revision'],
            'text_features': cfg['text_features'], 'clean_sha256': file_digest(private(cfg)/'audit/absa_clean.jsonl'),
            'main_revision': cfg['main_revision'], 'absa_revision': cfg['absa_revision'],
            'code': file_digest(Path(__file__))}
    signature = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    state_file = folder/'training_spec.json'
    if state_file.exists():
        saved_spec = json.loads(state_file.read_text())
        if saved_spec['signature'] != signature:
            require(hashlib.sha256(json.dumps(saved_spec['spec'], sort_keys=True).encode()).hexdigest()
                    == saved_spec['signature'], 'Historical training specification digest is invalid.')
            from .delivery import compatible_digest
            previous = dict(saved_spec['spec'])
            previous_code = previous.pop('code')
            current = dict(spec)
            current.pop('code')
            require(previous == current and compatible_digest('sentiment', previous_code),
                    'Training specification changed beyond the documented SQL compatibility patch.')
            # Retain the historical signature: do not rewrite checkpoints or manifests.
            signature = saved_spec['signature']
            print('Reusing the historical training signature under the documented SQL-only compatibility patch.')
        require(saved_spec['signature'] == signature,
                'Sentiment data/training settings changed; do not reuse or overwrite checkpoints.')
    else:
        require(not (folder/'lr.joblib').exists() and not (folder/'last_checkpoint.pt').exists(),
                'Legacy/partial sentiment artifacts lack a verifiable training spec; review before proceeding.')
        save_json(state_file, {'signature': signature, 'spec': spec})
    seed = cfg['sentiment']['seed']
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = [data[s] for s in ['train', 'validation', 'test']]
    y = lambda g: g[['negative', 'positive']].to_numpy(dtype='float32')
    metrics_path = folder/'aux_metrics.json'
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {
        'annotation_origin': 'AI-generated ABSA presence targets; not human sentiment truth',
        'star_exposure_during_annotation': 'unknown'}
    if (folder/'lr_complete.json').exists():
        lr_record = json.loads((folder/'lr_complete.json').read_text())
        require(lr_record['signature'] == signature and (folder/'lr.joblib').exists() and
                lr_record['artifact_sha256'] == file_digest(folder/'lr.joblib'), 'Completed LR artifact changed or missing.')
    if backend in ['lr', 'both'] and not (folder/'lr_complete.json').exists():
        vectorizer = TfidfVectorizer(preprocessor=norm, ngram_range=(1, 2), max_features=cfg['text_features'], min_df=2)
        x = vectorizer.fit_transform(tr.text)
        start = time.perf_counter()
        lr = MultiOutputClassifier(LogisticRegression(max_iter=1000, random_state=seed))
        lr.fit(x, y(tr))
        metrics['lr_training_seconds'] = time.perf_counter()-start
        joblib.dump((vectorizer, lr), folder / 'lr.joblib')
        for split, g in [('validation', va), ('test', te)]:
            prob = np.column_stack([p[:, 1] for p in lr.predict_proba(vectorizer.transform(g.text))])
            metrics[f'lr_{split}'] = binary_metrics(y(g), prob)
        save_json(metrics_path, metrics)
        save_json(folder/'lr_complete.json', {'signature': signature, 'artifact_sha256': file_digest(folder/'lr.joblib')})
    if backend == 'lr':
        return metrics
    if (folder/'bert_complete.json').exists():
        require((folder/'training_manifest.json').exists(), 'BERT completion marker lacks manifest.')
        done = json.loads((folder/'bert_complete.json').read_text())
        require(done['signature'] == signature and
                done.get('manifest_sha256') == file_digest(folder/'training_manifest.json') and
                all((folder/'bert'/name).exists() and file_digest(folder/'bert'/name) == digest
                    for name, digest in done.get('artifacts', {}).items()) and bool(done.get('artifacts')),
                'Completed BERT artifacts changed or missing; stop before reusing them.')
        return metrics
    # General-purpose encoder; no pretrained sentiment head is loaded.
    tokenizer = AutoTokenizer.from_pretrained(cfg['model_name'], revision=cfg['model_revision'])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg['model_name'], revision=cfg['model_revision'], num_labels=2,
        problem_type='multi_label_classification').to(device())
    for parameter in model.base_model.parameters():
        parameter.requires_grad = False
    last = cfg['sentiment']['train_last_layers']
    require(0 <= last <= len(model.bert.encoder.layer), 'Invalid train_last_layers.')
    if last:
        for layer in model.bert.encoder.layer[-last:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
    if model.bert.pooler is not None:
        for parameter in model.bert.pooler.parameters():
            parameter.requires_grad = True
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg['sentiment']['learning_rate'], weight_decay=0.01)
    settings = cfg['sentiment']
    batch = settings['batch_size']; accum = settings['gradient_accumulation']
    best, stale, best_state = -1., 0, None
    start = time.perf_counter(); log = []; start_epoch = 0; prior_seconds = 0.
    checkpoint = folder/'last_checkpoint.pt'
    if checkpoint.exists():
        require(resume, 'Partial BERT checkpoint exists. Inspect it and explicitly choose resume=True.')
        # Trusted project-created checkpoint includes RNG/optimizer, not model weights only.
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        require(saved.get('signature') == signature and 'best_state' in saved,
                'Legacy/incompatible BERT checkpoint cannot be resumed safely.')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device())
        best, stale, best_state = saved['best'], saved['stale'], saved['best_state']
        start_epoch, log, prior_seconds = saved['epoch'], saved['log'], saved['seconds']
        np.random.set_state(saved['numpy_state']); torch.set_rng_state(saved['torch_state'])
        if saved.get('cuda_state') is not None and torch.cuda.is_available():
            require(len(saved['cuda_state']) == torch.cuda.device_count(), 'Resume CUDA device count differs.')
            torch.cuda.set_rng_state_all(saved['cuda_state'])
    epochs_to_run = range(start_epoch, settings['epochs']) if stale < settings['patience'] else []
    for epoch in epochs_to_run:
        model.train(); optimizer.zero_grad()
        order = np.random.default_rng(seed+epoch).permutation(len(tr))
        for step, begin in enumerate(range(0, len(order), batch)):
            ids = order[begin:begin+batch]
            inputs = tokenizer(tr.iloc[ids].text.tolist(), padding=True, truncation=True,
                               max_length=settings['max_length'], return_tensors='pt').to(device())
            target = torch.tensor(y(tr.iloc[ids]), device=device())
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(**inputs).logits, target)/accum
            loss.backward()
            if (step+1) % accum == 0 or begin+batch >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step(); optimizer.zero_grad()
        prob = bert_predict(model, tokenizer, va.text.tolist(), cfg)
        score = f1_score(y(va), prob >= 0.5, average='macro', zero_division=0)
        log.append({'epoch': epoch+1, 'validation_macro_f1': float(score)})
        if score > best:
            best = score; stale = 0
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        else:
            stale += 1
        # Write a completed epoch to a temporary file before replacing the durable state.
        temporary = folder/'last_checkpoint.tmp'
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch+1,
                    'signature': signature, 'best': best, 'stale': stale, 'best_state': best_state,
                    'log': log, 'seconds': prior_seconds+time.perf_counter()-start,
                    'numpy_state': np.random.get_state(), 'torch_state': torch.get_rng_state(),
                    'cuda_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, temporary)
        temporary.replace(checkpoint)
        if stale >= settings['patience']:
            break
    require(best_state is not None, 'No valid BERT checkpoint.')
    model.load_state_dict(best_state)
    model.save_pretrained(folder / 'bert'); tokenizer.save_pretrained(folder / 'bert')
    metrics.update({'bert_training_seconds': prior_seconds+time.perf_counter()-start,
               'bert_total_parameters': sum(p.numel() for p in model.parameters()),
               'bert_trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
               'epochs': log, 'annotation_origin': 'AI-generated ABSA presence targets; not human sentiment truth',
               'star_exposure_during_annotation': 'unknown'})
    for split, g in [('validation', va), ('test', te)]:
        metrics[f'bert_{split}'] = binary_metrics(y(g), bert_predict(model, tokenizer, g.text.tolist(), cfg))
    save_json(folder / 'aux_metrics.json', metrics)
    save_json(folder / 'training_manifest.json', {
        'config': cfg, 'targets': ['negative_aspect_present', 'positive_aspect_present'],
        'train_text_ids': tr.text_id.tolist(), 'all_aux_text_ids': pd.concat(data.values()).text_id.tolist(),
        'all_aux_normalized_ids': pd.concat(data.values()).normalized_id.tolist(),
        'clean_data_sha256': file_digest(private(cfg)/'audit/absa_clean.jsonl'),
        'status': 'trained by user execution', 'device': str(device())})
    save_json(folder/'bert_complete.json', {'signature': signature, 'epochs_completed': len(log),
                                          'manifest_sha256': file_digest(folder/'training_manifest.json'),
                                          'artifacts': {p.name: file_digest(p) for p in (folder/'bert').glob('*') if p.is_file()}})
    return metrics


def cache_scores(cfg, main, backend='bert', max_new_texts=None, plan_only=False):
    """SQLite commits each batch. Cache key includes checkpoint/tokenizer/config digest."""
    folder = private(cfg) / 'sentiment'
    manifest_path = folder / 'training_manifest.json'
    require(manifest_path.exists(), 'Train both sentiment models before scoring.')
    paths = sorted((folder/'bert').glob('*')) if backend == 'bert' else [folder/'lr.joblib']
    fingerprint = hashlib.sha256(json.dumps({
        'files': {p.name: file_digest(p) for p in paths if p.is_file()},
        'manifest': file_digest(manifest_path), 'max_length': cfg['sentiment']['max_length'],
        'backend': backend}, sort_keys=True).encode()).hexdigest()
    cache = private(cfg) / f'sentiment/cache_{backend}.sqlite'
    requested = main[main.comment.str.strip().ne('')].drop_duplicates('text_id')
    require(max_new_texts is None or max_new_texts > 0, 'max_new_texts must be positive.')
    with sqlite3.connect(cache) as db:
        db.execute('CREATE TABLE IF NOT EXISTS scores (fingerprint TEXT, text_id TEXT, negative REAL, positive REAL, PRIMARY KEY(fingerprint,text_id))')
        known = {r[0] for r in db.execute('SELECT text_id FROM scores WHERE fingerprint=?', (fingerprint,))}
        pending = requested[~requested.text_id.isin(known)]
        missing_before = len(pending)
        progress_path = folder/f'progress_{backend}.json'
        plan = {'backend': backend, 'fingerprint': fingerprint, 'requested_unique_texts': len(requested),
                'cached_requested_texts': len(requested)-missing_before, 'pending_requested_texts': missing_before,
                'batch_size': cfg['sentiment']['inference_batch_size'], 'max_length': cfg['sentiment']['max_length'],
                'device': str(device()), 'plan_only': plan_only}
        if progress_path.exists():
            previous = json.loads(progress_path.read_text())
            if previous.get('fingerprint') == fingerprint and previous.get('newly_scored', 0) > 0:
                rate = previous['scoring_seconds']/previous['newly_scored']
                plan['estimated_remaining_seconds'] = rate*missing_before
                plan['estimate_basis'] = 'previous observed scoring run; hardware/batch/length effects may differ'
        if plan_only:
            save_json(folder/f'score_plan_{backend}.json', plan)
            return plan
        if max_new_texts is not None:
            pending = pending.head(max_new_texts)
        started = time.perf_counter()
        if len(pending):
            if backend == 'bert':
                model = AutoModelForSequenceClassification.from_pretrained(folder/'bert').to(device())
                tokenizer = AutoTokenizer.from_pretrained(folder/'bert')
            else:
                vectorizer, lr = joblib.load(folder / 'lr.joblib')
        batch = cfg['sentiment']['inference_batch_size']
        for begin in range(0, len(pending), batch):
            g = pending.iloc[begin:begin+batch]
            if backend == 'bert':
                try:
                    prob = bert_predict(model, tokenizer, g.comment.tolist(), cfg)
                except torch.cuda.OutOfMemoryError as error:
                    raise ReviewRequired('CUDA memory exhausted. Committed score batches are retained. Review resources and lower inference_batch_size explicitly; main scope was not reduced.') from error
            else:
                prob = np.column_stack([p[:, 1] for p in lr.predict_proba(vectorizer.transform(g.comment))])
            db.executemany('INSERT OR REPLACE INTO scores (fingerprint,text_id,negative,positive) VALUES (?,?,?,?)',
                           [(fingerprint, k, float(p[0]), float(p[1])) for k, p in zip(g.text_id, prob)])
            db.commit()
            save_json(progress_path, {**plan, 'newly_scored': begin+len(g),
                                      'scoring_seconds': time.perf_counter()-started,
                                      'remaining_requested_texts': missing_before-begin-len(g),
                                      'requested_scope_complete': missing_before == begin+len(g)})
        result = pd.read_sql_query('SELECT text_id, negative AS negative_score, positive AS positive_score FROM scores WHERE fingerprint=?',
                                   db, params=(fingerprint,)).set_index('text_id')
    save_json(folder / f'cache_{backend}_manifest.json', {'fingerprint': fingerprint, 'unique_scores': len(result),
                                                        'requested_scope_complete': bool(requested.text_id.isin(result.index).all()),
                                                        'requested_unique_texts': len(requested),
                                                        'remaining_requested_texts': int((~requested.text_id.isin(result.index)).sum())})
    return result


def read_scores(cfg, backend='bert'):
    folder = private(cfg) / 'sentiment'
    meta = json.loads((folder / f'cache_{backend}_manifest.json').read_text())
    with sqlite3.connect(folder / f'cache_{backend}.sqlite') as db:
        return pd.read_sql_query('SELECT text_id, negative AS negative_score, positive AS positive_score FROM scores WHERE fingerprint=?',
                                 db, params=(meta['fingerprint'],)).set_index('text_id')


def manual_evaluation(cfg, final=False):
    """Calibrate on human calibration only. Final labels never tune thresholds."""
    folder = private(cfg) / 'manual'
    mapping = pd.read_csv(folder/'mapping.csv')
    sample_spec = folder/'sample_spec.json'
    require(sample_spec.exists(), 'Manual sample lacks provenance receipt; review legacy files before using them.')
    sample = json.loads(sample_spec.read_text())
    require(sample['mapping_sha256'] == file_digest(folder/'mapping.csv') and
            sample['main_source_sha256'] == file_digest(private(cfg)/cfg['main_csv']) and
            sample['config_spec'] == {'manual':cfg['manual'], 'periods':cfg['split_periods'], 'seeds':cfg['seeds']},
            'Manual sample data/mapping/calendar configuration changed; stop before calibration/evaluation.')
    manifest = json.loads((private(cfg)/'sentiment/training_manifest.json').read_text())
    require(not set(mapping.text_id) & set(manifest['all_aux_text_ids']), 'Manual/aux exact overlap; stop.')
    require(not set(mapping.normalized_id) & set(manifest['all_aux_normalized_ids']), 'Manual/aux normalized overlap; stop.')
    partition = 'final' if final else 'calibration'
    labels = pd.read_csv(folder/f'{partition}.csv', keep_default_na=False)
    needed = mapping[mapping.partition.eq(partition)]
    require(labels.annotation_id.is_unique and set(labels.annotation_id) == set(needed.annotation_id), 'Manual ID mismatch.')
    joined = needed.merge(labels, on='annotation_id', validate='one_to_one')
    require((joined.text.map(text_id) == joined.text_id).all(), 'Human CSV text changed; annotation/score alignment is invalid.')
    for c in ['negative_present', 'positive_present', 'product_negative', 'service_negative', 'mixed', 'neutral', 'visibility_explicit', 'uncertain']:
        require(joined[c].astype(str).isin(['0', '1']).all(), f'Human labels incomplete: {c}. Never generate labels automatically.')
        joined[c] = joined[c].astype(int)
    require((joined.mixed == (joined.negative_present.eq(1) & joined.positive_present.eq(1)).astype(int)).all(), 'Inconsistent mixed labels.')
    require((joined.neutral <= (joined.negative_present.eq(0) & joined.positive_present.eq(0)).astype(int)).all(), 'Neutral conflicts with positive/negative presence.')
    require((joined.product_negative <= joined.negative_present).all() and (joined.service_negative <= joined.negative_present).all(), 'Inconsistent negative aspect labels.')
    result = {'partition': partition, 'origin': 'human supplied', 'strata_must_not_be_pooled_for_prevalence': True}
    # Validate both caches/outputs before writing either model's frozen thresholds.
    caches = {backend: read_scores(cfg, backend) for backend in ['lr', 'bert']}
    for backend, score in caches.items():
        require(joined.text_id.isin(score.index).all(), f'Missing {backend} manual scores.')
        if not final:
            require(not (private(cfg)/f'sentiment/thresholds_{backend}.json').exists(),
                    'Calibration already frozen or partial; inspect before restarting.')
    from .features import rule_signals
    rule_rows = pd.DataFrame([rule_signals(text) for text in joined.text], index=joined.index)
    result['rule_proxy_metrics'] = {}
    proxies = {
        'visibility_explicit': rule_rows.visibility,
        'product_negative': rule_rows[['topic_durability', 'topic_fit', 'topic_quality', 'topic_wrong_missing']].any(axis=1),
        'service_negative': rule_rows[['topic_packaging', 'topic_shipping', 'topic_seller']].any(axis=1)
    }
    for target, pred in proxies.items():
        result['rule_proxy_metrics'][target] = {}
        for stratum in ['random', 'enriched']:
            mask = joined.stratum.eq(stratum) & joined.uncertain.eq(0)
            if not mask.any():
                continue
            p, r, f, _ = precision_recall_fscore_support(joined.loc[mask, target], pred.loc[mask], average='binary', zero_division=0)
            result['rule_proxy_metrics'][target][stratum] = {'n': int(mask.sum()), 'precision': float(p), 'recall': float(r), 'f1': float(f)}
    for backend in ['lr', 'bert']:
        score = caches[backend]
        g = joined.join(score, on='text_id')
        require(g[['negative_score', 'positive_score']].notna().all().all(), 'Missing manual scores.')
        threshold_path = private(cfg)/f'sentiment/thresholds_{backend}.json'
        if not final:
            require(not threshold_path.exists(), 'Calibration already frozen; do not overwrite after final inspection.')
            calibration = g[g.uncertain.eq(0)]
            require(len(calibration), 'No certain human calibration labels.')
            thresholds = []
            for target, col in [('negative_present', 'negative_score'), ('positive_present', 'positive_score')]:
                require(calibration[target].nunique() == 2, f'Calibration lacks both classes for {target}.')
                grid = np.linspace(0.1, 0.9, 17)
                values = [f1_score(calibration[target], calibration[col] >= v, zero_division=0) for v in grid]
                thresholds.append(float(grid[int(np.argmax(values))]))
            save_json(threshold_path, {'thresholds': thresholds, 'calibration_sha256': file_digest(folder/'calibration.csv'),
                                       'selection': 'F1 on calibration only; random and enriched counts retained'})
        thresholds = json.loads(threshold_path.read_text())['thresholds']
        if final:
            frozen = json.loads(threshold_path.read_text())
            require(frozen['calibration_sha256'] == file_digest(folder/'calibration.csv'),
                    'Calibration changed after thresholds were frozen; stop final evaluation.')
        groups = {'random': g[g.stratum.eq('random')], 'enriched': g[g.stratum.eq('enriched')],
                  'high_rating': g[g.point.ge(4)], 'mixed': g[g.mixed.eq(1)], 'neutral': g[g.neutral.eq(1)],
                  'product_negative': g[g.product_negative.eq(1)], 'service_negative': g[g.service_negative.eq(1)]}
        result[backend] = {}
        for name, subset in groups.items():
            subset = subset[subset.uncertain.eq(0)]
            if not len(subset):
                result[backend][name] = {'n': 0, 'status': 'not estimable'}
                continue
            result[backend][name] = binary_metrics(subset[['negative_present', 'positive_present']].to_numpy(),
                                                   subset[['negative_score', 'positive_score']].to_numpy(), thresholds)
        result[backend]['uncertain_excluded'] = int(g.uncertain.sum())
    save_json(private(cfg)/f'sentiment/manual_{partition}_metrics.json', result)
    return result

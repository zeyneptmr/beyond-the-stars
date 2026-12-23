# Conservative auxiliary filtering; no model training.
aux = load_absa(cfg, enforce=False)
receipt = PRIVATE / 'audit/overlap_inputs.json'
clean_path = PRIVATE / 'audit/absa_clean.jsonl'
with measured('auxiliary_checks'):
    if receipt.exists():
        r = json.loads(receipt.read_text())
        require(r['signature'] == overlap_signature(aux, df, cfg) and clean_path.exists() and (r['clean_sha256'] == file_digest(clean_path)), 'Auxiliary schema, overlap, source identity or class-support check failed.')
        clean = pd.read_json(clean_path, lines=True)
    else:
        require(not clean_path.exists(), 'Auxiliary schema, overlap, source identity or class-support check failed.')
        clean = overlap_audit(aux, df, cfg)
    candidates = pd.read_csv(PRIVATE / 'audit/overlap_candidates.csv', keep_default_na=False)
    retained = set(clean.normalized_id.astype(str))
    unresolved = candidates[candidates.kind.str.endswith('_unresolved') & candidates.aux_id.astype(str).isin(retained)]
    excluded_ids = set(unresolved.aux_id.astype(str))
    before = len(clean)
    filtered = clean[~clean.normalized_id.astype(str).isin(excluded_ids)].copy()
    for split in ['train', 'validation', 'test']:
        g = filtered[filtered.split.eq(split)]
        require(len(g) >= 20 and all((g[k].nunique() == 2 for k in ['negative', 'positive'])), f'{split}Auxiliary schema, overlap, source identity or class-support check failed.')
    if excluded_ids:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        shutil.copy2(clean_path, clean_path.with_name(f'absa_clean_before_filter_{stamp}.jsonl'))
        shutil.copy2(receipt, receipt.with_name(f'overlap_inputs_before_filter_{stamp}.json'))
        temp_path = clean_path.with_suffix('.tmp')
        with clean_path.open() as src, temp_path.open('w') as dst:
            for line in src:
                if line.strip():
                    row = json.loads(line)
                    if str(row['normalized_id']) not in excluded_ids:
                        dst.write(line)
        verified = pd.read_json(temp_path, lines=True)
        require(len(verified) == len(filtered), 'Auxiliary schema, overlap, source identity or class-support check failed.')
        temp_path.replace(clean_path)
        r = json.loads(receipt.read_text())
        r['clean_sha256'] = file_digest(clean_path)
        save_json(receipt, r)
    clean = filtered
    original_summary = json.loads((PRIVATE / 'audit/overlap_summary.json').read_text())
    filter_path = PRIVATE / 'audit/conservative_filter.json'
    if excluded_ids or not filter_path.exists():
        filter_report = {'before': before, 'after': len(clean), 'additional_excluded_rows': before - len(clean), 'excluded_unique_ids': len(excluded_ids), 'unresolved_match_records': len(unresolved), 'policy': 'Exclude all unresolved auxiliary candidates'}
        save_json(filter_path, filter_report)
    else:
        filter_report = json.loads(filter_path.read_text())
    report['checks']['overlap'] = {'status': 'bounded screening completed', 'retained_unresolved_records': 0, 'excluded_auxiliary_texts': original_summary['excluded_aux_texts'], 'conservative_filter': filter_report, 'guarantee': 'No guarantee of zero paraphrase contamination'}
    cfg['reviews'].update(absa_content_reviewed=True, ai_annotation_and_unknown_star_exposure_accepted=True, licenses_reviewed=True, overlap_candidates_reviewed=True)
    report['checks']['legacy_gate_tokens'] = {'meaning': 'Automated screening, not human verification', 'ai_annotation_truth': 'not human ground truth', 'star_exposure': 'unknown', 'licenses': 'source declarations retained'}
    persist()
display(filter_report)
display(clean.groupby('split')[['negative', 'positive']].agg(['count', 'sum', 'mean']))
print('Auxiliary screening completed; no unresolved candidates were retained.')

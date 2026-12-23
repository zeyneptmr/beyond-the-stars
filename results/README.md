# Saved public evidence

Open **index.html** in a browser after unzipping. All 21 safe table displays and 19 saved plots can be inspected without Python, Drive, datasets or model files. No external JavaScript, fonts or network resources are used.

The evidence was extracted from the updated executed study notebook. `export_provenance.json` identifies its SHA256 and source cells/outputs. No notebook cell, training, inference or statistical analysis was run to produce this public export. The final edited notebook is not claimed to have been executed end to end.

## Main files

- `tables/forecast_summary.csv`: unchanged displayed clean/three-stress MAE/RMSE summaries. B1 is best on clean MAE/RMSE.
- `tables/sentiment_final_metrics.csv`, `stars_bert_comparison.csv`, `stars_bert_counts.csv`: human-verified AI-assisted reference evaluation. They are aggregate metrics, not private annotation rows.
- `auxiliary_sentiment_metrics.json`: full printed auxiliary LR/BERT metrics and training information, measuring AI-label agreement rather than human ground truth.
- `tables/event_support.csv`, `clean_risk_summary.csv`, `paired_product_bootstrap.csv`: completed risk and product-cluster bootstrap outputs.
- `tables/same_seed_robustness.csv`: stress versus the same trained seed; deterministic baselines use their single clean result. Three scenarios, seed 13, not the original 33-combination matrix.
- `tables/stars_or_bert.csv`: fixed supplementary OR-rule results, without threshold tuning.
- `tables/hdi_matched_products.csv`: exploratory product pairs identified only by anonymous Product labels. The original product-key mapping is not distributed.
- `tables/human_review_queue_support.csv`: queue counts only. No raw review queues or unverified human labels are published.
- `tables/demo_saved_replay.csv`, `demo_actual_head_forward.csv`, `recorded_demo_timing.json`: recorded replay and actual historical head-forward evidence, clearly distinguished from live execution while viewing this package.
- `source_identities.json`: declared immutable source revisions and the recorded main snapshot digest.

Tables preserve displayed precision; the explanatory text in some original cells was truncated. The resource log is included only as a truncated HTML/notebook preview, not a full CSV ledger. Full-precision private per-window and per-seed records were not supplied as separate public files, so they are not reconstructed. Eighteen plots preserve the original pixels. In `hdi_time_support.png`, only six legend text rectangles replace opaque keys with the table Product aliases. Pixels outside those rectangles, including all curves, axes and support counts, are unchanged. The edit regions and source/public pixel digests are recorded in `export_provenance.json`; image metadata is removed from all 19 plots.

The same-seed confidence intervals condition on the trained model and do not estimate stress-seed variability. Bootstrap intervals are exploratory marginal intervals without multiplicity adjustment. HDI ranking/time curves are descriptive, not validated true dissatisfaction estimates. Suspicion and visibility review queues still require human review.

The public package includes the canonical result files described above. Internal packaging and review records, private artifacts and earlier duplicate cell-index exports are excluded.

CSV index repair: `category_summary.csv` includes the category column; `auxiliary_label_support.csv` has a split column and unique negative/positive support fields; `manual_sample_support.csv` includes both partition and stratum. All labels and numeric entries come from the original notebook display.

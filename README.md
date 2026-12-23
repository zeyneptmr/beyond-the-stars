# Beyond the Stars

A YZM5110 individual project on Turkish e-commerce review text and rating histories.

We forecast the next 30-day **observed 1–2-star review fraction** from 90-day histories, and examine negative aspects inside high-rated reviews. The target is not all-customer dissatisfaction, verified product quality, or fraud.

## Main findings

| Method | Clean MAE | Clean RMSE |
|---|---:|---:|
| B1: past low-rating fraction | **0.017838** | **0.042923** |
| Numeric-only learned model N | 0.019930 | 0.051302 |
| Standard fusion F | 0.020268 | 0.052333 |
| Proposed fusion G | 0.020203 | 0.049906 |

Learned-model entries are means of three seed metrics, **not ensemble metrics**. B1 performed best. The small G–F difference is not evidence of a practically meaningful gain. Conflict/visibility/suspicion ablations did not establish a consistent clean benefit.

The supplementary text detector comparison used human-verified AI-assisted labels, not independently blinded human annotations. Among 69 usable random examples, the star rule found 3/7 negative-aspect examples (0 false positives, F1 0.600); BERT found 7/7 (5 false positives, F1 0.737). In 62 high-rated random examples, BERT found 4/4 with 4 false positives. Random and enriched samples must not be pooled to estimate prevalence.

Existing numeric tables and plot pixels were extracted from the executed notebook, without rerunning experiments. See [results provenance](results/export_provenance.json). The final revision itself has **not** been executed end to end. The updated executed notebook includes the completed product-bootstrap, risk, same-seed robustness, HDI and OR-rule analyses; their safe outputs are included. No statistics were recomputed during packaging.

## Review saved evidence without Drive

Unzip the package and open **[results/index.html](results/index.html)** in a browser. It contains all 21 safe table displays and 19 saved plots (18 original pixel arrays and one HDI figure with legend-only anonymization), including completed bootstrap/HDI, BERT evaluation, three robustness combinations and the historical live-demo results. No account, private file, installation or cell execution is required. GitHub also renders the retained outputs in the final notebook; CSV and JSON evidence can be reviewed directly.

The marginal product-bootstrap MAE-difference intervals were [0.00020, 0.00495] for G minus B1 and [0.00033, 0.00420] for N minus B1. The G minus F interval [-0.00130, 0.00119] included zero. Differences average seed losses; intervals are exploratory, unadjusted for multiple comparisons, and conditional on the fitted models. Positive differences favor the reference. Test support was 813 windows from 293 products, with 24 risk-positive windows from 16 products.

Three exploratory clothing-product pairs met the same-date/category, high-rated support >=30 and mean-star gap <=0.05 conditions. Their HDI differences are illustrative extremes, not causal evidence or a validated superior ranking. The fixed Stars OR BERT rule produced the same predictions as BERT on the evaluated strata, so it added no detections beyond BERT there. Human review queues remain unverified and are excluded from the package.

Displayed tables are rounded source outputs; private full-precision CSVs are not reconstructed. The HDI time plot uses the same anonymous Product aliases as the public tables. Only its six legend text rectangles were edited; curves, axes and numeric results are unchanged. `results/export_provenance.json` preserves the edit regions, anonymous labels and pixel digests without publishing the original product-key mapping. Exact replay and new model forward passes still require trusted private artifacts or a completed reproduction.

## Start in Colab

Use [notebooks/beyond_the_stars_final.ipynb](notebooks/beyond_the_stars_final.ipynb). Its English sections follow data preparation, sentiment learning, manual labels, scoring, forecasting, supplementary analysis, and demonstration.

1. Put `beyond_the_stars_public_review.zip` in your Drive workspace. The prepared ZIP contains only the allowlisted public project files, not private data.
2. Open the final notebook in Colab. Set `DRIVE_WORK_DIR` once in section 1 (default: `/content/drive/MyDrive/BeyondStarsWork`).
3. Keep `EXECUTION_MODE = 'archive'` to inspect the completed study. The ZIP is extracted into the **separate** `delivery_project/` directory. Existing `project/`, `state/`, `private/`, manifests and checkpoints are preserved. If a previous runtime imported the old `src` package, restart the runtime first. Do not replace an already extracted delivery directory silently; compare versions before an explicit update.
4. Run sections in order. Archive mode requires the owner's private bundle described below. It never trains, scores text, rebuilds windows or launches the old stress matrix. Supplementary analyses create new timestamped folders. The demo performs only a small frozen-head CPU forward pass on cached inputs.
5. If installation changed packages, restart as requested and rerun section 1. The notebook installs only missing/incompatible requirements.

Historical output cells remain visible for inspection without a private bundle. To run them again, the required artifacts must be supplied or reproduced. Do not mistake retained historical outputs for execution of this final revision.

### Required archive layout (private, never upload to GitHub)

```text
BeyondStarsWork/
  beyond_the_stars_public_review.zip
  delivery_project/                 # separate extracted delivery code
  state/simple_effective_config.json
  private/
    workflow/{main,windows_full}.joblib
    forecast/                       # manifests, reduced protocol, metrics, parts, fitted features, heads
    sentiment/                      # frozen thresholds, manifests, caches, original training artifacts
    feature_cache/signals_*.joblib
    manual/{mapping,calibration,final}.csv
    audit/absa_clean.jsonl
    analysis/                       # saved HDI and product-month summaries
```

Only load joblib/checkpoint files created by the trusted project. The source compatibility registry verifies known historical/current source digests; it does not certify untrusted model files.

### Fresh reproduction

Set `EXECUTION_MODE = 'reproduce'` **before** running the notebook. This uses `reproduction_state/` and `reproduction_private/`, separate from the completed study. Continue in the same mode to resume that new run. Do not copy its configuration over the archive configuration.

- [config.reproduction.json](config.reproduction.json) pins the observed study revisions, main CSV SHA256, calendar, 90/30-day windows, seeds and model settings. [config.json](config.json) remains the original unfilled template. Existing study config is not overwritten.
- Data access and auxiliary screening run first. We use ecommerce ABSA only and conservatively exclude unresolved auxiliary overlap candidates. Mixed aspect labels remain independent positive/negative targets.
- BERT adapts its final two encoder layers plus pooler/head for at most three epochs. GPU is recommended. The small forecast heads use CPU.
- A separate bounded smoke diagnostic never substitutes for full results.
- Section 7 stops for completion of private `calibration.csv` and `final.csv`. Resume at section 8 after saving valid CSVs. No labels are auto-filled. Thresholds are selected from calibration only.
- Batch scoring fills missing cache entries. Committed batches survive interruptions. There is no mandatory 10,000-text manual tranche loop. OOM requires an explicit batch-size reduction; checkpoint/tokenizer/length changes are different experiments.
- Forecast reproduction runs the complete clean model matrix at seeds **13, 42, 2026**. Only three fixed robustness combinations run at seed **13**: `missing_text_0.25`, `missing_numeric_1.0`, `missing_text_1.0`. The last two suppress complete branches and dependent cross features; the first removes raw historical review texts. No rating/text corruption or synthetic-conflict matrix is claimed. The raw 25% test can still require substantial CPU feature work.
- New annotations, floating-point environments and stochastic training may differ from the historical study. Exact replay requires the private frozen artifacts. No foundation-model retraining is involved.

Python 3.12/Linux/Colab is the intended environment. [requirements.txt](requirements.txt) specifies bounded dependency ranges, **not a verified lock file**. New executions save actual package versions in a new private `delivery_runtime/` folder. The exact original environment freeze remains in the owner's Drive state and was not supplied locally. GPU availability and dependencies are checked by the notebook; the final pipeline was not run by the delivery agent.

Optional CLI equivalents, after preparing a **separate** reproduction config:

```bash
python -m pip install -r requirements.txt
python -m src.run inspect --config config.reproduction.json
python -m src.run fetch-absa --config config.reproduction.json
# Use notebook sections 4–10 for conservative overlap filtering, manual labels and scoring.
python -m src.run full --config /path/to/reproduction_state/config.json --reduced-robustness
python -m src.delivery --config /path/to/state/simple_effective_config.json
python -m unittest discover -s tests -v
```

The original CLI `full` without `--reduced-robustness` retains the historical larger protocol for compatibility; it is not the recommended delivery path. The final notebook never calls it. Do not call `full` on the old archive after updating sources: archive replay uses the read-only validator instead.

## Small runnable demo

Section 15 loads the frozen G head at seed 13 and two selected cached histories. It displays a typical case and an incorrect warning case, then performs actual head forward passes under normal and missing-numeric inputs. No BERT inference or all-product feature rebuild runs. Stored prediction replay is labeled separately; future targets are used only to explain errors, not as model inputs. The example-selection rule is explanatory and does not choose a model or threshold.

The public repository contains saved aggregate demo tables, not trained heads or review caches. Running the actual learned demo needs the trusted private artifacts or completion of a fresh reproduction. There is no public pretrained checkpoint supplied here. A fallback presentation recording has not been created by the delivery agent.

## Methods and limitations

- Train: 2022-12-12–2024-09-30; validation: 2024-09-30–2025-05-07; test: 2025-05-07–2025-12-13, all half-open. Histories and targets stay within one split. Product overlap across splits is allowed; this is temporal forecasting, not unseen-product generalization.
- Retrospective observed date extents are not verified collection coverage. Publication availability, deletions and omissions remain unknown. Future-volume and observed-span selection affect generalizability.
- Forecast text inputs use train-fitted TF-IDF/SVD, aspect probabilities and topic-cue summaries; they are not BERT embeddings. Numeric inputs use rating/date histories. The small learned gate is a predictive mechanism, not a verified epistemic trust score.
- HDI retains its original definition: detected negative-aspect share among high-rated nonempty review texts. It is an automatic indicator with false positives, not true dissatisfaction prevalence. Positive-aspect probability is not a calibrated star-valence scale.
- ABSA-TR labels are AI generated; annotation-time exposure to ratings is unknown. We do not train on new star-derived sentiment labels. Human verification of AI-assisted final labels does not remove all bias.
- Product-bootstrap analyses average seed losses, with marginal exploratory intervals. They are distinct from the older F-referenced ensemble bootstrap. Three stress combinations with one seed do not establish general corruption/conflict robustness.
- Topic rules indicate co-occurrence, not verified aspect polarity. Visibility expressions do not prove platform behavior. Suspicion/repetition candidates are not fraud truth.

## Data, model and sharing conditions

Recorded source-card declarations at the pinned study snapshots:

| Source | Revision | Declared license |
|---|---|---|
| [Trendyol reviews](https://huggingface.co/datasets/Doukan/trendyol-turkish-product-reviews) | `3b390598dac913449a75b624a06e985a1c5d726c` | CC BY-NC 4.0 |
| [ABSA-TR](https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr) | `530528cc10b8c73161516254aa1ccf44f8981691` | CC BY-SA 4.0 |
| [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-uncased) | `6cb8cd880acc6f7d9723161b573fce0dfd23b39b` | MIT |

These declarations do not resolve all review privacy or model/data derivative release questions. Raw reviews, manual labels, caches, weights and private provenance remain excluded. No code license has been selected on the author's behalf. AI assistance was used for implementation/report preparation and reference annotation; the author retains responsibility for verification and claims.

## Public submission

The public package contains the runtime code, configurations, final notebook, execution instructions, offline tests and safe experimental evidence. Internal packaging scripts, delivery checklists and review records are retained locally and are not distributed. Initialize the public project in its own repository rather than staging a parent directory. No push has been performed.

See [execution instructions](docs/run_instructions.md), [source compatibility](docs/source_compatibility.json) and [result provenance](results/export_provenance.json). The final course PDF, public URL, pinned submission commit/tag and recording remain author delivery tasks. Updating the public notebook with newly executed supplementary outputs requires another privacy review.

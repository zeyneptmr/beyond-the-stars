# Data and human annotation

Raw data belongs outside the repository in `private_dir` (default
`../beyond-the-stars-private`). No dataset is bundled here.

Expected local files:

```text
main.csv
coverage.csv                 # OPTIONAL: only coverage_mode=documented; never invented
absa-tr/train.jsonl
absa-tr/validation.jsonl
absa-tr/test.jsonl
manual/mapping.csv           # SECRET FROM ANNOTATOR: stars, stratum, partition, text hash
manual/calibration.csv       # generated blank labels; annotator fills
manual/final.csv             # separate generated blank labels; annotator fills
```

The checked-in `manual_annotation_template.csv` has headers only. It contains no
reviews, example labels, stars or personal identifiers. Actual sampling is user-run.

## Observation protocol

Default retrospective_observed mode needs no coverage file. Product-level
first/last recorded review dates define an observed timestamp extent only. An
input+target interval must fit [first_observed,last_observed+1day); the added day
is only an exclusive-boundary convention for the final recorded calendar day.
No later review, continuous collection or absent-period activity is inferred.
Unknown omissions, deletions, visibility time and within-range gaps remain limitations.
Audit observed_date_extents.csv (including maximum observed gap),
observation_protocol.json, window_support.csv and windows.csv. Outcomes describe
the retained snapshot reviews, conditional on date-span/history/future-volume
filters. Filtering by last observed date can favor persistent/high-volume products.
No-future-review targets remain missing; they are not zero dissatisfaction.
Documented mode is an explicit alternative only when real collection evidence exists.

## Annotation protocol

The instructions below describe the intended text-only annotation procedure.
The executed study used **human-verified AI-assisted labels**. It does not claim
independent blinded human annotation or independent inter-annotator agreement.
Whether the evaluator saw model outputs during verification must be documented
by the author; hiding stars in the template alone does not establish blindness.

Read text alone. Do not consult product pages, stars, model predictions, sampling
stratum or mapping. Use 0/1 for every field other than notes:

- `negative_present`: an explicit or reasonably clear negative evaluation,
  complaint or unmet expectation about any aspect.
- `positive_present`: a positive evaluation of at least one aspect.
- `product_negative`: negative product attribute/function/fit/quantity; a shipping
  complaint alone is not negative product quality.
- `service_negative`: seller, shipping or service complaint.
- `mixed`: both positive and negative aspects; must equal the conjunction of the
  first two fields. Do not resolve mixed to an overall positive/negative label.
- `neutral`: descriptive/non-evaluative content with neither positive nor negative
  evidence. Absence of certainty is not automatically neutrality.
- `visibility_explicit`: explicit statement of a rating motive involving visibility
  or publication. A contradictory rating is not sufficient.
- `uncertain`: sarcasm, ambiguous reference, insufficient context or unresolved
  annotation decision. Add notes. Uncertain rows are excluded from headline metrics
  and their counts remain visible.

Calibration and final files contain disjoint normalized texts. Random (120) and
enriched (80) sampling strata are held in the private mapping and later reported
separately; 40% of each stratum is calibration sampled from the training calendar
period, 60% final sampled from the test period. No future labels calibrate HDI.
Do not infer natural
prevalence from the enriched sample. If the requested enrichment budget is
unavailable the sampler stops, rather than filling with unapproved alternatives.

Only calibration labels choose negative/positive detection thresholds. They do
not fine-tune BERT or Logistic Regression. Final labels evaluate both models and
high-rating complaint detection. Do not select a model by its final-label score;
the forecasting backend is predeclared BERT. If BERT fails, report the result and
seek a decision rather than switching silently.

ABSA supervision detects any negative/positive aspect, including service aspects.
Product versus service separation is a limited rule-based supporting analysis,
validated with the manual fields. It is not a trained aspect extraction system.
AI-labeled auxiliary validation/test scores measure agreement with AI labels;
manual Trendyol scores measure agreement with the human-verified AI-assisted
reference, with the limitations above.

Overlap audit excludes auxiliary exact/near matches to main texts, and cross-split
auxiliary duplicates. Main scope is retained. Near search uses bounded shared-token
candidates and string similarity; paraphrases or token-disjoint copies can remain.
Review unresolved/common-token/short-text entries before opening the training gate.

# v0.11 — Topic and Context Intelligence

Planned, not implemented. Gmail read-only; defer Outlook and UI redesign. Freeze the existing v0.10 model and report.

1. Data and benchmarks: acquire a rights-cleared topical corpus or map documented labels; separately annotate topic, action/importance, spam preference and phishing. Use sender/thread/template groups, source-disjoint and temporal holdouts when available. Reserve untouched test sets and label real Gmail locally; no raw mail export.
2. Topic: compare word/character TF-IDF LR/SVM, cached E5 LR, hybrid models and calibrated evidence fusion. Compare English/multilingual NLI with E5 individually; eliminate mandatory agreement. Evaluate parent/child categories, ambiguous and incomplete content, and selective risk/coverage.
3. Importance: train an independent context model for requests, deadlines, informational vs actionable messages; report important-class recall, precision, macro F1.
4. Security: preserve v0.10 stack as baseline, training-only hard-positive/negative mining, source/template leakage audit, independent public corpus, real prevalence sensitivity. Separate spam from marketing and phishing. Suppress model-only caution from unvalidated detector; preserve corroborated warnings and incomplete-evidence state.
5. Compute: reuse verified caches only when record IDs, preprocessing, encoder revision, token limits, normalization, ordering and hashes match; incremental cache and model-stage checkpoints. GPU only if verified; compare throughput and prediction parity.
6. Evaluation gates: aim for topic >=90% coverage and >=98% accepted precision, phishing >=95% recall and <=0.5% one-sided upper FPR bound, <=0.25% legitimate upper FPR bound (stretch targets 0.25% and 0.10% respectively). Assess cluster dependence and independent corpus transfer, never select thresholds on test. Importance recall target >=95%, precision target >=90%. No production gate or achieved result claimed. Preserve manual corrections and encrypted local data.

Delivery: v0.11a dataset/benchmark, v0.11b topic/importance, v0.11c phishing/compute, consolidated v0.11 shadow evaluation.

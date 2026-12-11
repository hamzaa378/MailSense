# Research findings through v0.14 source preparation

## Evidence boundary

The latest supplied full Windows experiment is v0.13. The v0.14 source has a development regression result but no supplied real-corpus Windows report. Metrics below are observed on the stated earlier experiments, not v0.14 outcomes. The JSON files in `findings/` preserve aggregate public-corpus output from the supplied console records; raw logs and private Gmail records are not distributed. The private pilot was unlabelled, so it cannot establish Gmail accuracy. All model releases remain advisory.

## 1. Original phishing benchmark (v0.10)

29,996 deduplicated sampled corpus records (mixed email/SMS, source independence not established); template-group partitions: 10,000 train, 4,999 stack, 4,999 calibration, 4,999 policy, 4,999 test. Selected stacked ensemble with sigmoid calibration and threshold 0.938640186397371. Test confusion matrix (non-phishing/phishing): [[3321, 11], [177, 1490]].

| Metric | Held-out within-corpus result |
|---|---:|
| Accuracy | 96.24% |
| Precision | 99.27% |
| Recall | 89.38% |
| F1 | 94.07% |
| ROC-AUC | 99.80% |
| Average precision | 99.62% |
| Overall FPR | 0.3301% |
| One-sided 95% FPR upper bound | 0.5459% |
| Ham FPR | 0% observed (upper bound 0.1797%) |
| Brier score | 0.01313 |

The corpus gate did not pass (recall below 95%, overall FPR upper bound above 0.5%). An alternative policy-only operating point was not evaluated on the held-out test and should not be claimed as test performance. The v0.11c hard-positive/hard-negative refinement retained the original model; the inspected test thereafter is a development replay. See `v010_original_corpus.json` and `v011c_phishing_refinement.json`.

## 2. Topic and importance classification

v0.11b supported 9 of 16 topic heads: synthetic seed test macro F1 86.27%, micro F1 90.79%, exact match 85.57%; strict coverage 0%. Importance and action achieved promising seed-test metrics, not real Gmail accuracy. Seven categories lacked supervised support. v0.11c semantic prototype diagnostics improved 19/32 (59.38%) to 28/32 (87.50%) on authored multilingual examples, with 16/32 abstentions under a fixed margin.

v0.13 added all 16 topic heads and four importance levels using 2,754 earlier synthetic seed records and 600 authored records, with no new human-annotated real emails in topic/priority training. Split: 3,050 train, 76 calibration, 76 policy, 152 test; 19 policy groups and 38 test groups. Legacy topic positives can be partial, and absent labels are not assumed negative. Topic test aggregate covers 136 complete-label rows.

| Metric | v0.13 topic | v0.13 importance |
|---|---:|---:|
| Macro F1 | 52.45% | 59.74% |
| Micro F1 | 54.60% | 66.45% |
| Exact match | 37.50% | 66.45% |
| Suggestion coverage | 74.26% | 100% |
| Strict coverage | 0% | 0% |

Topic F1 was 0 for Newsletter, Greetings and Other; Finance 17.39%, Events and invitations 28.57%, Work 41.03%, Travel 45.45%, Customer support 46.15%, Personal 50%, Job and career 51.85%, Academic 84.21%, Account onboarding 85.71%, Content and discussions 88.89%; Shopping, Promotions and Security reached 100% on only 8–12 positive examples each. High-priority recall was 12.5% (1/8 positives). Do not compare v0.11b and v0.13 F1 as a controlled improvement: their label spaces, test partitions and data differ. No real-world topic/priority quality gate passed. See `v013_consolidated.json` for per-label metrics.

## 3. Historical real-English domain adaptation (Enron)

Frozen top-1 result: 3.03% (21/693); restricted three-class diagnostic: 13.85% accuracy. Labels are mapped coarse historical genres, not complete topic annotations. E5 Logistic Regression group-disjoint development CV: 85.71% accuracy, 55.63% macro F1, 62.93% balanced accuracy, below majority accuracy 88.74%. A single connected group contains 555/693 records (~80.1%). Group isolation was preserved rather than weakened to balance folds. Largest-group v0.12 adaptation: class/group-balanced model 87.57% accuracy and 56.03% macro F1, with one evaluation group; v0.13 context models did not improve macro F1. Frozen predictions replayed exactly. No independent real-email accuracy claim. See v0.11, v0.12 and v0.13 reports.

## 4. Phishing external transfer failures

| Corpus and operating point | Evaluated records | Recall | FPR | ROC-AUC |
|---|---:|---:|---:|---:|
| SpaPhish Spanish, frozen v0.10 | 1,339 | 9.17% | 7.84% | 65.51% |
| SpearPhishMX Spanish, frozen v0.10 on new test | 638 | 16.16% | 3.45% | 63.89% |
| SpearPhishMX, adapted within-corpus exploratory threshold | 638 | 91.59% | 21.26% | 94.46% |
| Zenodo English, frozen v0.10 | 1,993 | 0% | 0% observed | 98.10% |
| Nazario 2025 English, frozen v0.10 | 348 | 0% | undefined | undefined |

SpaPhish: 62 TP, 614 FN, 52 FP, 611 TN. Exact/prefix overlap screening and bounded approximate checks do not establish source independence. Individual E5 LR scored 69.98% ROC-AUC, above the frozen ensemble; lexical LR and SVM were below 50%. This suggests domain-sensitive representations, not a validated new model. Spanish adapted classifier degraded on SpaPhish and source-retention replays; strict threshold rejected all. Multilingual research is deferred.

Zenodo was predominantly synthetic (1,900 generated retained; 93 original of uncertain provenance). The frozen detector predicted all 1,993 negative: 997 TN and 996 FN. Brier 0.48469, despite high ranking AUC. This indicates a calibration/operating-point transfer failure; a threshold must not be selected on these benchmark labels. Nazario was positive-only: 0/348 flagged; no precision, specificity or AUC can be estimated. v0.13 new English security stage skipped after heuristic filtering retained 12,386/29,996 original mixed email/SMS rows; class support was insufficient. A successful execution marker is not a trained-model success. See v0.11c, v0.12 and v0.13 reports.

## 5. CPU and resource results

Windows confirmed 16 logical processors, 2-thread budget, below-normal scheduling priority and affinity restricted to two logical CPUs; no GPU research execution. v0.11 consolidated replay: 66.516 s with zero new inference rows. v0.12: 1,575.875 s, v0.13: 975.422 s. v0.12 16-example CPU benchmark: FP32 median batch latency 370.40 ms, INT8 264.78 ms (1.399x speedup), state size 470.69 MB to 406.60 MB, mean cosine 0.98225, minimum 0.97255. The numerical gate failed; FP32 remains the accepted encoder. This is not end-to-end inbox latency or accuracy evidence. Total historical corpus embeddings: 45,783 across seven corpora (not necessarily unique emails). Preserve existing caches, but do not assume compatibility after encoder or preprocessing changes.

## 6. Latest v0.14 implementation (not yet a verified Windows experiment)

Independent binary security support checks, raw-email acquisition and screened training, native/transfer models, group-level statistical gates, separate review thresholds, priority evidence, offline header/URL/impersonation indicators and saved-checkpoint recovery. The v0.14 local archive recorded 255 development tests passed; the source-only export separately passed 253 with 3 explicit vendor skips. New archival ham controls are historical; source and period confounding remain a major risk. Full new-dataset execution, legitimate-mail validation and modern 16-topic annotations are still pending. No claim of improved v0.14 phishing recall or false-positive rate is made.

## 7. Conclusion

The main finding is that strong within-corpus classification does not imply real-email transfer or acceptable risk decisions. Real, rights-cleared, representative labeled email and independent calibration/evaluation groups are more valuable than another large ensemble. Keep statistical gates, negative results, frozen benchmark evidence, and abstention; do not promote models until the intended domain has sufficient evidence.

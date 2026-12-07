# v0.10 research results

Windows user-reported execution, December 7, 2026. Original archive SHA-256: `8665457bb8fcce8e4698da82facbb9cd55dc1c5a69b80ccb4bf6d7f7499ac6f1`. Original full release: 157/157 regression tests, 17.833 s. This export excludes MailGuard vendor code, and its full test suite has not been rerun.

29,996 distinct records; 28,180 template/source groups. Partitions: train 10,000; stack 4,999; calibration 4,999; policy 4,999; test 4,999. Selected stack with sigmoid calibration; policy threshold 0.938640186397371.

| Held-out metric | Value |
|---|---:|
| Precision | 99.2672% |
| Recall | 89.3821% |
| False-positive rate | 0.3301% |
| FPR upper 95% bound | 0.5459% |
| Ham FPR | 0% observed |
| Ham FPR upper 95% bound | 0.1797% |
| Spam FPR | 0.6603% |
| ROC-AUC | 0.998048 |
| Average precision | 0.996183 |
| Brier | 0.013132 |
| TN / FP / FN / TP | 3321 / 11 / 177 / 1490 |

Corpus gate: FAIL. Advisory only. Aggregate-corpus, approximate template grouping, not proven source-disjoint or independent real-mail validation. Comparisons with v0.9 are not paired. Gmail shadow: 11 messages, zero threshold crossings, 10 spam and 1 legitimate top-class prediction; no labels, no accuracy claim. Topic coverage 3/11 from v0.9. No provider or stored classification changes from the shadow run.

# Future scope — one consolidated release per milestone

English only, Gmail first, CPU only, local privacy, no mandatory Gmail annotation, no automatic mailbox mutation during research. Multilingual and Outlook remain deferred. Do not equate a successful software run with research acceptance. Proposed scope is not implemented or guaranteed.

| Milestone | Priority work | Exit evidence |
|---|---|---|
| v0.14 acceptance (first) | Run existing local release once; diagnose per-class support, raw-corpus provenance, skipped stages, calibration and high-priority replay. Do not repeat older training. | Structured report, model and cache hashes; measured advisory/strict results; failures recorded. |
| v0.15 — English security and practical review | Recover supported English binary tasks, trustworthy email-vs-SMS provenance, obtain contemporary legitimate controls, compare native vs transfer candidates, out-of-domain abstention, source/temporal holdouts, sender and authentication evidence. | Separate calibration/policy/test; positive and negative external cohorts; frozen baseline comparison at common operating points; group-level FPR bounds. |
| v0.16 — Real email topics and priority | Rights-cleared real English 16-topic multilabel corpus, clear annotation definitions, class/group-balanced sampling, representative rare categories, real priority/action/deadline labels, promotion versus unwanted-spam distinction. | Per-label F1, micro/macro F1, exact match, coverage/precision, high-priority recall and group-aware confidence; no synthetic-only quality claim. |
| v0.17 — Local user-facing Gmail intelligence | Incremental read-only synchronization, local search, categories/priority filters, review queue, contextual explanations, encrypted corrections and reversible local organization. | End-to-end local usability, encrypted persistence, account isolation, crash recovery and no provider writes. |
| v0.18 — Efficient CPU inference and adaptive learning | Cache reuse with content/encoder/preprocessing identities, batch sizing, FP32 baseline, ONNX and selective quantization, bounded CPU training, staged checkpoints, optional user feedback. | Latency/RAM and downstream parity on real data; no quantized model promotion if quality gate fails. |
| v0.19 — Security hardening and release candidate | Threat model, untrusted MIME/HTML parsing limits, hardened attachment sandbox, safe URL indicators without fetching, dependency audit, provenance/permissions, adversarial and failure testing. | Isolation tests, no unsafe execution/network or unauthorized writes, complete regression and independent quality evaluation. |
| v1.0 — Validated local English Gmail assistant | Combine only validated features; optional explicit-consent provider actions only after separate design and authorization; rollback, docs, accessibility. | All release gates passed and remaining limitations disclosed. |

## Long-term model targets (aspirational, not results)

- Topic macro F1 ≥90% on representative real English multi-label data; accepted precision ≥98%, accepted coverage ≥90%, support for all 16 topics.
- High-priority recall ≥95% and precision ≥90%; independent action/deadline evaluation.
- Phishing recall ≥95%, precision ≥99%, false-positive rate ≤0.25% as a stretch goal, and conservative row/group-level bounds (0.5% all non-phishing and 0.25% ham as existing research objectives). Evaluate prevalence-adjusted precision, calibration, confidence intervals and source shift. A strict ham-only gate does not certify all non-phishing mail.
- No deployment when data support is insufficient; no test-set threshold tuning; frozen benchmark replays are development evidence, not fresh validation.
- For zero errors, at least 149 independent accepted groups are needed to demonstrate a 2% one-sided 95% error upper bound; at least 1,197 independent negative groups for a 0.25% upper bound. Correlation reduces effective evidence.

## Research-paper scope

Possible questions: (1) How does within-corpus performance differ from source/temporal transfer? (2) Does semantic/structural fusion improve the recall/FPR trade-off on independent real mail? (3) Does domain-aware calibration and abstention improve reliability under shift? (4) How do CPU latency and downstream classification change after quantization? Use matched data, preregistered metrics, frozen baselines, ablations, group-aware uncertainty and reproducible manifests. Negative findings are valuable. Publication is possible only after adequate data rights, real independent validation and a defensible comparison design.

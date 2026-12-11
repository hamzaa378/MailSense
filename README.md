# MailSense

**CPU-first, privacy-oriented English email intelligence — research prototype, v0.14 source snapshot.**

MailSense is a local Python application and reproducible research framework for read-only Gmail retrieval, encrypted local email storage, topic classification, importance and action detection, and advisory phishing/spam analysis. English is the active scope; multilingual research is retained as historical evidence. No automatic mailbox writes, live attachment execution or URL visits are authorized by the research pipeline.

## Status

- Latest source: v0.14 (development-tested; full Windows research acceptance pending).
- Latest verified Windows research run: v0.13, 240 regression tests passed. Its new English security training was skipped due to insufficient class support.
- Source-only export: 253 tests passed, 3 vendor-only tests skipped (256 total including a new fail-closed test), 13.976 seconds in the export development environment. This is **not** the full local v0.14 acceptance suite.
- Research evidence does **not** establish dependable real-world phishing detection, sixteen-topic accuracy, or production readiness.

## Repository guide

| Location | Purpose |
|---|---|
| `app.py`, `providers.py`, `vault.py` | Local application, read-only provider access, encrypted storage |
| `classifier.py`, `decision_pipeline.py`, `context_nlp.py` | Baseline classification and contextual evidence |
| `research_v10.py`, `research_v011b.py` through `research_v014.py` | Supervised and cross-domain research |
| `context_v013.py`, `context_v014.py`, `predict_v013.py`, `predict_v014.py` | English contextual and advisory prediction |
| `cpu_v011.py` through `cpu_v014.py` | CPU resource management |
| `RUN_V014.ps1` | Historical local research runner requiring existing local research assets and optional vendor source |
| `run_public_tests.py` | Source-only offline regression suite |
| `findings/` | Aggregate public-corpus experiment reports reconstructed from supplied execution output |
| `docs/RESEARCH_FINDINGS.md` | Main findings and limitations |
| `docs/RELEASE_HISTORY.md` | Development milestones and acceptance distinctions |
| `docs/ROADMAP.md` | Prioritized future work and acceptance gates |
| `docs/REPRODUCIBILITY.md` | Dataset provenance, execution and privacy boundaries |
| `docs/LOCAL_V014_WORKFLOW.md` | Original v0.14 local-release instructions (not a standalone public runner) |

## Offline source tests

Use a separate Python 3.12 virtual environment (the existing Windows CPU-only Python environment can also be reused if compatible). The original local research scripts expect locally acquired models and datasets; they do not download or include private Gmail records in this repository. Install the CPU-only variant of PyTorch appropriate for your platform and the listed project dependencies. See the reproducibility guide for details. From the repository directory:

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
python run_public_tests.py
```

The test runner explicitly skips only the three MailGuard-vendor-dependent tests when the optional source is absent. It adds a test that scanning fails closed in that configuration. It does not suppress other failures. The regression tests use fixtures; they are not real-mail accuracy measurements.

## Publication boundaries

No trained models, raw public or private email data, personal logs, OAuth credentials, vaults, or virtual environments are included. MailGuard upstream code is deliberately omitted because redistribution permissions are unresolved. The original local release remains intact outside this export. Do not add vendor code or raw email archives to GitHub. No blanket open-source license is asserted; confirm ownership and third-party rights before public release. A private repository is the recommended initial publication destination.

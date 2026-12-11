# Reproducibility and data governance

## Data sources and use

| Source | Role and limitation |
|---|---|
| `locuoco/the-biggest-spam-ham-phish-email-dataset-300000` (Hugging Face) | Original mixed email/SMS 29,996-record research sample; source separation not proven; check upstream rights before reuse. |
| `imnim/multiclass-email-classification`, `weijianzhg/email-triage-action-seed` (Hugging Face) | Synthetic topic/action seeds; not real-inbox evidence. |
| https://bebop.berkeley.edu/enron_email.html | Human-annotated historical coarse genres; rights and privacy restrictions apply. Large connected group limits validation. |
| https://data.mendeley.com/datasets/hz2d6gz7pc/5 | SpaPhish v5, CC BY 4.0 as recorded in project provenance; Spanish external development benchmark, not training. |
| https://data.mendeley.com/datasets/h4bxjk84jb/2 | SpearPhishMX v2, public sanitized subset; Spanish adaptation, multilingual track deferred. |
| https://huggingface.co/datasets/readerbench/ro-business-emails | Romanian business email dataset, Apache 2.0 as recorded; deferred. |
| https://zenodo.org/records/23954793 | Phishing validation v3, CC BY 4.0 as recorded; predominantly generated benchmark. |
| https://monkey.org/~jose/phishing/ | Nazario hand-classified phishing archives; 2025 frozen positive-only evaluation; 2023/2024 v0.14 acquisition planned. |
| https://spamassassin.apache.org/old/publiccorpus/ | Historical legitimate and spam archives; v0.14 acquisition support, original sender copyrights retained. |

Source metadata and exact fingerprints are retained where available in aggregate JSON reports. These references document historical acquisition, not newly verified live availability or legal clearance. Do not redistribute raw mail. Keep public data and credentials outside Git tracking; only use trusted local model bundles. The corpus archives are treated as untrusted text input; do not open attachments or follow URLs.

## Source-only test environment

Use a compatible CPU-only Python environment. The historical Windows environment was Python 3.12, CPU PyTorch, scikit-learn and the listed boosting/transformer dependencies. For a new environment, install CPU PyTorch from its official distribution for the selected platform (do not install CUDA packages), then use `requirements.txt`, `requirements-v10.txt`, `requirements-transformer.txt`, `requirements-v011a.txt` as needed. Dependencies in these files are ranges, not an exact platform lock. No credentials, network or real transformer weights are needed by the fixture test suite. `run_public_tests.py` is the source-only test entry point; `python -m unittest discover` is the original full local suite and is expected to fail the optional vendor integration tests without that vendor. The public runner skips exactly these three named tests and checks fail-closed behavior. Existing environment reuse avoids reinstalling large packages.

## Evidence

`findings/*.json` contains aggregate objects reconstructed from original supplied console JSON for v0.10, v0.11c, v0.11, v0.12 and v0.13. They are not fresh reruns. Source console transcripts and private mailbox statistics are omitted. Original source hashes and cache fingerprints identify earlier runs, not files contained here. Reports may include historical note fields and class metrics; no raw email bodies are included. The published research is not independently reproducible from this archive alone: datasets and model assets must be obtained separately with appropriate rights, and the historical local pipeline references earlier assets. Use `docs/LOCAL_V014_WORKFLOW.md` and the original full local package for the existing machine. Do not force a previously inspected benchmark into new training or policy selection.

## Windows acceptance

The verified v0.13 run used two CPU threads, below-normal priority, 2-CPU affinity and no GPU. v0.14 full Windows evidence is pending. For the original local v0.14 folder, execute `RUN_V014.ps1 -Threads 2` and inspect `research_runs/consolidated_v014/report.json` (especially per-stage statuses). The GitHub-safe export deliberately excludes the MailGuard vendor, and therefore is not a replacement for that full local package or its raw-data/model caches. Preserve previous release folders until an asset migration is validated.

## Publication checklist

- Commit only the reviewed source export and aggregate research reports. No private archives, cache directories, keys, tokens, personal logs, raw corpora or vendor source.
- Prefer a private GitHub repository until ownership, third-party source and data rights are resolved. No blanket license is granted by this export.
- Review `git status` and `git diff --cached --stat` before committing. If previous tracked artifacts are sensitive, stop and resolve them before pushing; `.gitignore` cannot untrack prior commits or erase history.
- No repository remote was created or changed by this export.

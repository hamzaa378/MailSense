# Release history and evidence

| Version | Major milestone | Regression test count / evidence |
|---|---|---|
| v0.1 | Rule-based classification and local interface | 12 (development) |
| v0.2 | TF-IDF/ML, local transformer NLP | 25 (development) |
| v0.3 | Boosting, calibration, abstention and risk indicators | 36 (development) |
| v0.4 | Optional MailGuard inspection bridge | 54 (development) |
| v0.5 | AES-GCM local vault, integrated pipeline | 70 (Windows) |
| v0.6 | Gmail read-only retrieval, MIME handling | 89 (Windows) |
| v0.7 | Contextual rules and review reduction | 101 (Windows) |
| v0.8 | Importance, contextual and security analysis | 128 (Windows) |
| v0.9 | E5, NLI and phishing model assets; public corpus pilot | 147 (Windows) |
| v0.10 | 29,996-row grouped phishing ensemble, calibration and policy | 157 (Windows) |
| v0.11a | Dataset schema, topic taxonomy and leakage-aware evaluation | 171 (Windows) |
| v0.11b | Nine supervised topics and importance/action heads | 182 (Windows) |
| v0.11c + HF1 | Expanded semantic diagnostics, hard-case mining, SpaPhish parser fix | 197 (Windows HF1) |
| v0.11 + HF1 | Frozen parity, Enron adaptation, CPU manager and Windows handle fix | 210 (Windows HF1) |
| v0.12 | Romanian/Spanish adaptation, INT8 benchmark (gate failed) | 221 (Windows) |
| v0.13 | English-only 16-topic/four-priority architecture, external benchmarks; new security stage skipped | 240 (Windows) |
| v0.14 | Security task recovery, raw email pipeline, review cues and conservative gates | 255 (original local development suite); Windows pending |
| v0.14 source-only export | GitHub-safe code, public aggregate evidence, optional-vendor-safe regression entry point | 253 passed, 3 skipped; 256 total including added test |

Earlier development history is summarized rather than publishing historical ZIPs containing the optional vendor source. The retained source is the consolidated v0.14 implementation, including earlier research scripts and tests. This archive does not recreate historical Git commits or claim that earlier versions were pushed to a remote.

The original v0.14 ZIP SHA-256 is `75219e72ae6433ac4a7893c58b570593f2f0bbb5ba20d41b645f1dc7e48b4243`. All 135 original manifest entries were verified before export. Inherited Python modules, historical runners and requirements were copied byte-for-byte. README, ignore rules, public test runner, research documentation and aggregate reports are export-specific additions. The original archive is not modified. The original local `SOURCE_BASE.txt` contained a mismatched base ZIP hash, so it is not used as evidence of the immediate source lineage here.

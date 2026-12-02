# Changelog for LLM-Enhanced-DDA-Link-Prediction

Prepared from `the five original research notebooks (source archive)` and manuscript revision 17.

| File | Packaging changes |
| --- | --- |
| `01_generate_descriptions_and_embeddings.ipynb` | Retained the GPT-4o workflow used by the supplied trainers, including the original prompt builders, response arguments and 510-token biomedical pooling. Removed the earlier custom prompt and alternate checkpoint experiments, direct-input MolT5/BioLinkBERT trials, and duplicate diagnostics. Added explicit generation switches and a local output directory per run and encoder. |
| `02_generate_factorial_embeddings.ipynb` | Replaced in-notebook cloning and private paths with a configured LLM-DDA checkout and local description archives. Retained the two jobs, data-key alignment, tokenizer preflight, API batching, checkpoint validation, output manifest, and final vector checks. |
| `03_train_main_experiments.ipynb` | Added presets for all nine configurations and the four dataset-specific multi-embedding pairs. Replaced the shared feature staging directory with direct reads of the configured artifacts. Moved feature-array writes into each run directory. Removed the unused early-stopping helper and setup cells. |
| `04_train_additional_experiments.ipynb` | Added both factorial presets and separate run directories. Removed the private wheel installation cell. Retained this notebook's final metric, CUDA selection, and fold checkpoint resume. The run wrapper checks its settings and input hashes before reusing a run directory. |
| `05_statistical_analysis.ipynb` | Replaced private archive discovery with configurable local input folders. Retained candidate matching, source and split verification, fold summaries, paired tests, and optional non-Hybrid checkpoint inference. Added explicit switches for inventory and analysis. |
| `config.py` | Centralized paths, model IDs, experiment presets, and run metadata. New training runs record the settings, dependency versions, upstream commit if available, and hash of each input. |
| `graph_model.py` | Moved the shared graph loading, feature construction, DDA edge removal, and model definitions out of the duplicated notebook cells. File reads and writes use configured paths. |
| `README.md`, `requirements.txt`, `.gitignore` | Added setup, data and model provenance, all run instructions, and exclusions for local artifacts and credentials. |
| `docs/STATISTICAL_ANALYSIS.md`, `docs/AUDIT.md`, `VALIDATION_REPORT.md` | Added methods, manuscript-reported values, issues and proposals for author review, and validation evidence. |

All five notebooks retain their filenames and `.ipynb` format. Saved outputs, execution counts, and Colab/widget metadata were cleared. Credentials are read from the environment only when an OpenAI stage is enabled. The original inputs remain separate from generated files. The source comparison and runtime checks are reported in [VALIDATION_REPORT.md](VALIDATION_REPORT.md).

## Publication naming

Renamed the repository directory, shared modules (`config.py`, `graph_model.py`), notebook imports and root discovery, environment-variable prefix (`LLM_DDA_`), statistical archive filenames, and internal project labels. Added companion archive extraction guidance. The asset directory layout, experiment presets and scientific computations are unchanged. Static notebook validation, Python compilation and a comparison of all 44 training presets against the supplied package passed. No training or API calls were performed for this naming update.

## Final repository identity

Set the public repository name to `LLM-Enhanced-DDA-Link-Prediction` and added its URL to the README. Standardized the environment-variable prefix to `LLM_DDA_`. The five notebooks and `graph_model.py` are byte-for-byte unchanged from the previous package. The only executable source change is the three environment-variable names in `config.py`. Default paths, experimental presets and scientific computations are unchanged. No live training or API calls were performed.

## Local publication preparation, 3 December 2026

- Integrated the supplied companion archive and the pinned LLM-DDA checkout into the local, ignored `assets/` tree. Verified all 103 manifested inputs by size and SHA-256.
- Added `python -m scripts.validate_repository` to check the archived datasets, descriptions, embeddings, and all 44 configuration input paths. The `--smoke` option runs initialized CPU forward passes and synthetic metric checks using the packaged implementations.
- Updated the README, audit, and statistical guide for the installed asset layout, verified execution commands, and outstanding Table 9 provenance. Replaced the previous validation summary with evidence from the actual archive and identified synthetic checks separately.
- Extended `.gitignore` to cover archives, private materials, credentials, and local artifacts. At the end of the initial integration, all five notebooks, both experimental Python modules, the dependency pins, and all 58 generated data files matched their supplied bytes.

## Historical Colab environment documentation

- Recorded the author-confirmed Colab `2026.07` runtime, NVIDIA Tesla T4, and CUDA 11.8 package pins. Corroborated the runtime and T4 selection in the archived additional notebook's metadata and documented the evidence limits of its cleared installation outputs.
- Added separate files for the historical CUDA pins and the local CPU validation dependencies. Restored the official DGL index command, documented the CPython 3.12 local-wheel option, and ignored local wheel files.
- Updated the README, validation report, and Markdown setup notes in notebooks 03 and 04. Retained the executable cells, original device selection, and scientific modules. The validation report records potential compatibility issues with stock Colab packages and the scope of the DGL 1.1.3 CPU checks.

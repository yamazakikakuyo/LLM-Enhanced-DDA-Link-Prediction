# LLM-Enhanced-DDA-Link-Prediction

Research code accompanying the manuscript *Leveraging Large Language Model Embeddings For Node Semantic Enrichment in Drug Repositioning Link Prediction*.

The notebooks compare semantic inputs for drug–disease association prediction in the LLM-DDA framework using B-, C-, F-, and R-Dataset. The paper's main results, two additional factorial runs per dataset, and post-hoc statistical analysis have separate entry points. [Repository on GitHub](https://github.com/yamazakikakuyo/LLM-Enhanced-DDA-Link-Prediction)

| Notebook | Role |
| --- | --- |
| [01_generate_descriptions_and_embeddings.ipynb](notebooks/01_generate_descriptions_and_embeddings.ipynb) | Optionally generate GPT-4o descriptions and the five updated embedding sets. |
| [02_generate_factorial_embeddings.ipynb](notebooks/02_generate_factorial_embeddings.ipynb) | Align the saved descriptions and optionally encode the two additional factorial inputs. |
| [03_train_main_experiments.ipynb](notebooks/03_train_main_experiments.ipynb) | Run one of the nine historical main configurations per dataset, reported in Tables 3–6. |
| [04_train_additional_experiments.ipynb](notebooks/04_train_additional_experiments.ipynb) | Run the two additional factorial configurations from Table 7. |
| [05_statistical_analysis.ipynb](notebooks/05_statistical_analysis.ipynb) | Verify archived predictions, reconstruct folds, and run the C/F comparisons in Table 9. |

The [experimental audit](docs/AUDIT.md) identifies implementation and provenance issues requiring author review. See the [change log](CHANGELOG.md) and [validation report](VALIDATION_REPORT.md) for the scope of the package.

## 1. Set up the environment

Run the commands for your environment from the repository root.

### Local CPU validation

Use CPython 3.11 on Linux x86-64. The smoke checks ran in Ubuntu WSL2 with Python 3.11.18, PyTorch `2.3.1+cpu`, DGL `1.1.3`, and RDKit `2024.3.1`. The matching DGL wheel is `dgl-1.1.3-cp311-cp311-manylinux1_x86_64.whl`. Numerical equivalence with the historical CUDA stack remains untested. [DGL CPU wheels](https://pypi.org/project/dgl/1.1.3/#files)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pip check
python -c 'import torch, dgl, rdkit; print(torch.__version__, dgl.__version__, rdkit.__version__)'
python -m jupyter lab
```

For notebook 05's saved-CSV analysis alone, install `requirements.txt`. The packaged defaults leave API calls, training, and archive analysis disabled. Notebook 05's synthetic metric self-test runs without archive files.

### Historical Google Colab environment

The author confirms Google Colab runtime `2026.07` with an NVIDIA Tesla T4 GPU (16 GB VRAM). The saved additional-experiment notebook corroborates the runtime and T4 selection in its metadata. Google's published base image lists Ubuntu 22.04.5 LTS and Python 3.12.13. [Colab runtime catalog](https://research.google.com/colaboratory/runtime-version-faq.html)

| Component | Historical pin |
| --- | --- |
| DGL | `2.4.0+cu118` |
| PyTorch | `2.3.1+cu118` |
| CUDA build | `11.8` |
| TorchData | `0.8.0` |
| RDKit | `2024.3.1` |

Use the historical pins in a separate Colab session with runtime `2026.07` and a T4, or a matching CPython 3.12 Linux x86-64 environment with the Colab dependencies available. The `cp312-cp312-manylinux1_x86_64` DGL wheel targets CPython 3.12 on glibc-based x86-64 Linux. The historical requirements file records the four package pins. [PyTorch CUDA 11.8 wheel index](https://download.pytorch.org/whl/cu118/torch/)

**Official DGL index.** The original main notebook used this index. The pinned command preserves the URL. The TLS connection to it failed from the validation host.

```bash
python -m pip install -r requirements-colab-cu118.txt \
  --find-links https://data.dgl.ai/wheels/torch-2.3/cu118/repo.html
```

**Local DGL wheel.** The original additional notebook used the wheel named below when the official download was unavailable, according to the author. Set the path to a copy of that wheel on your machine or Colab session.

```bash
wheel=/path/to/dgl-2.4.0+cu118-cp312-cp312-manylinux1_x86_64.whl
python -m pip install -r requirements-colab-cu118.txt "$wheel"
```

After either install, restart the Colab session and check the resolved environment. Colab's stock GPU image ships PyTorch `2.11.0+cu128` and newer companion packages, which can conflict after installing the historical pins. Saved installer output is unavailable. [Colab GPU package snapshot](https://raw.githubusercontent.com/googlecolab/backend-info/ec53f93fe44a9cab118dc5451527b18e36e1a643/pip-freeze.gpu.txt) · [Environment evidence and compatibility](VALIDATION_REPORT.md#historical-environment-evidence-and-compatibility)

```bash
python --version
python -m pip check
python -c 'import torch, dgl; print(torch.__version__, dgl.__version__, torch.version.cuda, torch.cuda.is_available())'
nvidia-smi --query-gpu=name,memory.total --format=csv
```

The saved notebook 03 selects CPU at `DEVICE_ID = 0`, including in a GPU-enabled runtime. Notebook 04 selects `cuda:0` when available. The T4 metadata records the configured accelerator. Per-run device use requires the original run settings or logs. [Experimental audit](docs/AUDIT.md)

## 2. Stage the inputs

Use the archived LLM-DDA snapshot if available. The public commit below matches all 45 baseline manifest entries. The revision used for each historical run remains unverified. Supply files whose reuse is permitted, and load pickle files and checkpoints from trusted sources.

```bash
mkdir -p assets
git clone --no-checkout --config core.autocrlf=false https://github.com/Somewhat120/LLM_DDA.git assets/llm_dda
git -C assets/llm_dda checkout --detach 49f4af6cb65a912108d3c2c0644593d6a89df5fc
```

| Default location | Required contents |
| --- | --- |
| `assets/llm_dda/data/<dataset>/` | Headerless `drug_dis.csv`, `drug_sim.csv`, and `dis_sim.csv`. The B-Dataset trainer also reads `disease.csv` and `protein_disease.csv`. |
| `assets/llm_dda/data/<dataset>/` | `drug.csv` and `disease.csv` for entity lists. For factorial generation, `drug_desc.csv` and `desease_desc.csv` (upstream spelling) supply the GPT-4 text. |
| `assets/llm_dda/feat/<dataset>/` | `LLM_drug_emb.pkl` and `LLM_disease_emb.pkl` for reference Ada; `BERT_drug_emb.pkl` and `BERT_disease_emb.pkl` for reference BioBERT and the legacy graph-only loader. |
| `assets/descriptions/gpt-4o-2024-08-06/` | The two archived `text_generation_drug.pkl` and `text_generation_disease.pkl` dictionaries. The original path labeled this GPT-4o workflow with an `_new` suffix. |
| `assets/embeddings/<description-model>/<encoder>/<dataset>/` | `LLM_new_drug_emb.pkl` and `LLM_new_disease_emb.pkl` for updated and additional factorial inputs. Keep the original dictionary order. |
| `assets/historical/<dataset>/<configuration>/` | Saved historical `result.csv`, and any original fold-ID matrices, model checkpoints, and logs for verification. Custom archive roots can be set in notebook 05. |

`<dataset>` is `Bdataset`, `Cdataset`, `Fdataset`, or `Rdataset`. The corresponding drug count, disease count, and number of positive pairs are `(269, 598, 18416)`, `(663, 409, 2532)`, `(593, 313, 1933)`, and `(894, 454, 2704)`. The order of nodes in the similarity and DDA matrices must match the entity CSVs and embedding dictionaries. The trainer reads `dict.values()` in insertion order.

The companion `LLM-DDA-Research-Data.zip` contains the study-generated descriptions and embeddings, the generated and baseline manifests, and the archival validation tables. Obtain the companion ZIP separately and set `archive` to its downloaded path. Verify the archive before extracting its `assets/` tree into the repository root.

```bash
archive=/path/to/LLM-DDA-Research-Data.zip
printf '%s  %s\n' '5e718a978a02cbc0845e4ee6c1ff4168204c6bfce3e1cf6a8081d9e82fcc15e1' "$archive" | sha256sum --check
python -m zipfile --extract "$archive" .
python -m scripts.validate_repository
```

After installing the CPU dependencies, run the graph, model, and metric checks. These use the verified inputs and initialized weights. The metric consistency checks use synthetic scores.

```bash
python -m scripts.validate_repository --smoke
```

Set `LLM_DDA_ASSETS_DIR`, `LLM_DDA_LLMDDA_ROOT`, or `LLM_DDA_OUTPUT_DIR` before starting Jupyter to use another location. Relative values are interpreted from the repository root. Input directories and run outputs are excluded from version control by default.

### Language models and checkpoints

| Role | Model or checkpoint used by the supplied workflow |
| --- | --- |
| Reference description generation | `gpt-4-0125-preview`. Use the published descriptions and reference embeddings. |
| Updated description generation | `gpt-4o-2024-08-06`. Uses the baseline prompt builders and Responses API with `max_output_tokens=450`. Other sampling settings use API defaults. |
| General-purpose embeddings | `text-embedding-ada-002`, `text-embedding-3-small`, and `text-embedding-3-large`. Uses default dimensions. The factorial notebook checks for 1,536 dimensions. |
| BioBERT | `dmis-lab/biobert-v1.1` for the retained GPT-4o branch. The public LLM-DDA generation source names the same ID for reference BioBERT. Use the released reference artifacts for reference rows. |
| PubMedBERT | `NeuML/pubmedbert-base-embeddings`. |
| BioLinkBERT | `michiyasunaga/BioLinkBERT-base`. |

The biomedical encoders use blocks of up to 510 tokens and add CLS and SEP. The code mean-pools each block's last hidden states, then takes the mean across blocks. Cosine normalization occurs in the training loader. Model IDs are recorded as used in the supplied code. Immutable Hugging Face revisions and historical API embedding snapshots were unavailable. Use the original archived vectors for a result-level replication.

### Optional GPT-4o generation

In notebook 01, enable `GENERATE_DESCRIPTIONS` for a new GPT-4o description run or set `DESCRIPTION_INPUT` to the saved dictionaries. Set `ENCODER` to `SMALL`, `LARGE`, `'BioBERT'`, `'PubMedBERT'`, or `'BioLinkBERT'` to select one encoder. OpenAI stages require `ALLOW_PAID_API = True` and `OPENAI_API_KEY` in the kernel environment. Local biomedical encoders load their public tokenizer and model files from the Hugging Face cache or Hub.

New description and embedding files go under `outputs/generation/main/<RUN_ID>/descriptions/` and `outputs/generation/main/<RUN_ID>/embeddings/`. To use those files, stage the relevant model directories under `assets/descriptions/` and `assets/embeddings/` with the layout above. Use a new run ID for repeat generation of an existing encoder. Regeneration is a new run with its own provenance.

## 3. Run the main experiments

Open notebook 03. Set `DATASET`, `CONFIGURATION`, and a new `RUN_ID`. The supplied seed default is `0`. Set `SEED` to the recorded seed when reproducing a known run. After staging the inputs, set `RUN_TRAINING = True` and run top to bottom. Repeat for each dataset and configuration to cover the 36 main combinations.

| `CONFIGURATION` | Description model | Encoder and training mode |
| --- | --- | --- |
| `graph_only` | — | Graph features only (`none`). Supply the reference BioBERT pair for auxiliary graph construction by the legacy loader. |
| `reference_ada` | GPT-4 | `text-embedding-ada-002`, `LLM` / `graph_ae` |
| `reference_biobert` | GPT-4 | BioBERT, `BERT` / `graph_ae` |
| `updated_small` | GPT-4o | `text-embedding-3-small`, `LLM_new` / `graph_ae` |
| `updated_large` | GPT-4o | `text-embedding-3-large`, `LLM_new` / `graph_ae` |
| `updated_biobert` | GPT-4o | BioBERT, `LLM_new` / `graph_ae` |
| `updated_pubmedbert` | GPT-4o | PubMedBERT, `LLM_new` / `graph_ae` |
| `updated_biolinkbert` | GPT-4o | BioLinkBERT, `LLM_new` / `graph_ae` |
| `multi` | GPT-4o | Dataset-specific pair below, `Hybrid` / `graph_ae` |

| `DATASET` | Encoders for `multi`, in input order |
| --- | --- |
| `Bdataset` | `text-embedding-3-large` + `BioBERT` |
| `Cdataset` | `text-embedding-3-small` + `BioBERT` |
| `Fdataset` | `text-embedding-3-small` + `BioBERT` |
| `Rdataset` | `text-embedding-3-small` + `PubMedBERT` |

The original Top-15 preprocessing, HeteroGCN, semantic attention and decoder are retained. Positives and unobserved pairs are split separately by shuffled five-fold `KFold`. Held-out positives are removed from both directions of the DDA relations before fitting. Training uses Adam, maximum learning rate `0.01` with the original cyclic schedule, zero weight decay, 5,000 epochs, dropout `0.4`, hidden dimension `128`, and `BCEWithLogitsLoss` with positive weight `n_train_negative / n_train_positive` on training pairs. The cyclic schedule uses a base learning rate of `0.001`, `step_size_up=20`, `gamma=0.995`, `exp_range` mode, and no momentum cycling. B-Dataset retains the original disease–protein feature branch.

Results pool the five held-out score sets. The original metric routine uses 999 sampled score thresholds and trapezoidal AUROC and AUPR. It classifies scores at or above the first sampled threshold attaining maximum pooled F1 as positive. Accuracy, precision, recall, and F1 use that threshold. The epoch monitor continues to use the scikit-learn AUROC and average-precision functions.

## 4. Run the additional factorial experiments

Table 7 combines four main results with two additional results per dataset. Supply the saved additional embedding pairs or use notebook 02 to produce them from the original descriptions. In notebook 02, enable `RUN_PREFLIGHT` to check mapping and token counts. After it succeeds, setting `RUN_EMBEDDING_API = True` submits both jobs to OpenAI. The notebook keeps resumable batch checkpoints and writes dimension and order checks plus an output manifest. Stage the outputs from `outputs/generation/factorial/<RUN_ID>/embeddings/` in `assets/embeddings/` before training.

| Description model | `text-embedding-ada-002` | `text-embedding-3-small` | BioBERT |
| --- | --- | --- | --- |
| `gpt-4-0125-preview` | `03` / `reference_ada` | `04` / `factorial_reference_small` | `03` / `reference_biobert` |
| `gpt-4o-2024-08-06` | `04` / `factorial_updated_ada` | `03` / `updated_small` | `03` / `updated_biobert` |

For each of the eight additional runs, open notebook 04, set `DATASET`, `CONFIGURATION`, `SEED`, and `RUN_ID`, and set `RUN_TRAINING = True`. It uses the original factorial trainer, including its threshold-by-threshold count routine. `RESUME_EXISTING = True` resumes completed folds in the same run directory when the input hashes and run settings match. Use the planned inputs and a distinct run ID for each new run. The method's weight-only resume behavior is described in the [audit](docs/AUDIT.md).

The trainers write `run_settings.json`, fold checkpoints, `logs.log`, held-out `result.csv`, plots, and any intermediate feature arrays under `outputs/training/<main|factorial>/<dataset>/<configuration>/seed-<seed>/<RUN_ID>/`. The headerless score matrix follows the shape and order of `drug_dis.csv`, with one held-out prediction per pair.

## 5. Verify archived predictions and analyze fold variability

Use notebook 05 with authenticated historical prediction matrices for `reference_biobert` and `updated_small` on both C-Dataset and F-Dataset. Set `RUN_INVENTORY = True`, verify matches and source provenance, then configure the exact run paths and fold identities before enabling `RUN_FOLD_ANALYSIS`. The four archived prediction matrices and fold provenance are pending. [Statistical analysis guide and manuscript-reported Table 9 summary](docs/STATISTICAL_ANALYSIS.md)

## Attribution

This repository adapts LLM-DDA by Yaowen Gu, Zidu Xu, and Carl Yang. Cite the accompanying manuscript and the LLM-DDA paper when using this work. The source and companion data have separate redistribution requirements. Their release clearance is pending. See the [experimental audit](docs/AUDIT.md).

- Gu, Y., Xu, Z., and Yang, C. (2024). *Empowering Graph Neural Network-Based Computational Drug Repositioning with Large Language Model-Inferred Knowledge Representation*. Interdisciplinary Sciences: Computational Life Sciences. [DOI](https://doi.org/10.1007/s12539-024-00654-7) · [Upstream repository](https://github.com/Somewhat120/LLM_DDA)

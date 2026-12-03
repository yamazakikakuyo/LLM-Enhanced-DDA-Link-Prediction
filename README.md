# LLM-Enhanced-DDA-Link-Prediction

Code and experiment inputs for *Leveraging Large Language Model Embeddings For Node Semantic Enrichment in Drug Repositioning Link Prediction*. The study compares graph-only, single-embedding, and multi-embedding configurations for drug–disease association prediction on B-, C-, F-, and R-Dataset.

## Colab setup

The author-confirmed environment used Google Colab `2026.07` with an NVIDIA Tesla T4 GPU (16 GB VRAM). The `requirements.txt` pins PyTorch `2.3.1+cu118`, DGL `2.4.0+cu118`, TorchData `0.8.0`, and RDKit `2024.3.1`. The DGL wheel requires CPython 3.12 on glibc-based Linux x86-64 and matches the PyTorch CUDA 11.8 build. [Colab runtime catalog](https://research.google.com/colaboratory/runtime-version-faq.html)

Clone or download the repository. Run one of the following commands from its root. In a Colab notebook, use `%cd` to set the working directory and `%%bash` to run the installation block.

**Official DGL index.** The original main notebook used this index. The command uses the recorded version pins.

```bash
python -m pip install -r requirements.txt \
  --find-links https://data.dgl.ai/wheels/torch-2.3/cu118/repo.html
```

**Local DGL wheel.** If the index is unavailable, point this command at an existing copy of the wheel used by the additional experiment notebook.

```bash
wheel=/path/to/dgl-2.4.0+cu118-cp312-cp312-manylinux1_x86_64.whl
python -m pip install -r requirements.txt "$wheel"
```

Restart the session after installation. Run `python -m pip check` and verify the imports before starting a run. The stock Colab image includes a newer PyTorch build and companion packages that can conflict with the historical pins. [Colab GPU package list](https://raw.githubusercontent.com/googlecolab/backend-info/ec53f93fe44a9cab118dc5451527b18e36e1a643/pip-freeze.gpu.txt)

```bash
python -c 'import torch, dgl, rdkit; print(torch.__version__, dgl.__version__, rdkit.__version__, torch.version.cuda, torch.cuda.is_available())'
```

## Experiment inputs

| Directory | Contents |
| --- | --- |
| `assets/baseline/data/` | Four datasets with entity lists, similarity matrices, DDA labels, and reference GPT-4 descriptions |
| `assets/baseline/feat/` | Reference Ada and BioBERT embeddings |
| `assets/descriptions/gpt-4o-2024-08-06/` | The saved drug and disease description dictionaries |
| `assets/embeddings/<description-model>/<encoder>/<dataset>/` | Saved embeddings for the updated and additional factorial configurations |

The [baseline manifest](assets/baseline_manifest.csv) lists 45 input files from the pinned LLM-DDA revision. The [generated input manifest](assets/manifest.csv) lists 58 files with their SHA-256 checksums. Keep the original entity and embedding order when using these files. [LLM-DDA baseline revision](https://github.com/Somewhat120/LLM_DDA/tree/49f4af6cb65a912108d3c2c0644593d6a89df5fc)

Set `LLM_DDA_ASSETS_DIR`, `LLM_DDA_LLMDDA_ROOT`, or `LLM_DDA_OUTPUT_DIR` before opening the notebooks to use custom paths. An existing `assets/llm_dda/` remains the default baseline for earlier local checkouts.

## Run the experiments

Open a notebook from `notebooks/`. Saved inputs are ready for notebooks 03 and 04. The generation notebooks are optional.

| Notebook | Entry point |
| --- | --- |
| [01_generate_descriptions_and_embeddings.ipynb](notebooks/01_generate_descriptions_and_embeddings.ipynb) | Select `DESCRIPTION_INPUT` and `ENCODER` to encode saved text, or enable `GENERATE_DESCRIPTIONS` for a new GPT-4o run. OpenAI stages require `ALLOW_PAID_API = True` and `OPENAI_API_KEY`. |
| [02_generate_factorial_embeddings.ipynb](notebooks/02_generate_factorial_embeddings.ipynb) | Enable `RUN_PREFLIGHT` to align saved descriptions. Set `RUN_EMBEDDING_API = True` with `OPENAI_API_KEY` to generate the two factorial inputs. |
| [03_train_main_experiments.ipynb](notebooks/03_train_main_experiments.ipynb) | Run one of nine main configurations on one dataset. Tables 3–6 cover all 36 runs. |
| [04_train_additional_experiments.ipynb](notebooks/04_train_additional_experiments.ipynb) | Run `factorial_reference_small` or `factorial_updated_ada` on one dataset. Table 7 includes the eight additional runs. |
| [05_statistical_analysis.ipynb](notebooks/05_statistical_analysis.ipynb) | Inventory saved predictions and compare fold AUPR on C- and F-Dataset. See [statistical analysis](#statistical-analysis). |

For notebook 03 or 04, set `DATASET` to `Bdataset`, `Cdataset`, `Fdataset`, or `Rdataset`. Select a `CONFIGURATION` from `MAIN_EXPERIMENTS` or `FACTORIAL_EXPERIMENTS` in [config.py](config.py). Set `SEED` and a unique `RUN_ID`, then enable `RUN_TRAINING` to fit five folds. The default `DEVICE_ID = 0` in notebook 03 selects CPU under the original device check. Notebook 04 selects `cuda:0` when available and can resume completed folds with `RESUME_EXISTING = True` for a matching run.

Training writes settings, checkpoints, metrics, and the held-out score matrix to `outputs/training/<main|factorial>/<dataset>/<configuration>/seed-<seed>/<RUN_ID>/`. Optional generation writes to `outputs/generation/`. To train with newly generated embeddings, stage them under the input layout above.

## Statistical analysis

For Table 9, supply the original headerless `result.csv` matrices for `reference_biobert` and `updated_small` on both C- and F-Dataset in label-matrix order. Use `assets/historical/` or set `SOURCE_ROOTS`. Enable `RUN_INVENTORY`, confirm the run identities and matching fold assignments in notebook 05, then enable `RUN_FOLD_ANALYSIS`.

## Attribution

Cite the accompanying manuscript and the original LLM-DDA work when using this repository. Gu, Y., Xu, Z., and Yang, C. (2025). *Empowering Graph Neural Network-Based Computational Drug Repositioning with Large Language Model-Inferred Knowledge Representation*. Interdisciplinary Sciences: Computational Life Sciences, 17, 698–715. [DOI](https://doi.org/10.1007/s12539-024-00654-7)

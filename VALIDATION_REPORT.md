# Validation report for LLM-Enhanced-DDA-Link-Prediction

Local integration and validation completed on 3 December 2026. The archived inputs passed verification for all 44 presets, and ten initialized CPU forward passes passed. Historical Table 9 verification is pending the original predictions and split provenance.

## Local CPU validation environment

The isolated Ubuntu WSL2 environment used Linux x86-64, Python `3.11.18`, PyTorch `2.3.1+cpu`, DGL `1.1.3`, RDKit `2024.3.1`, NumPy `1.26.4`, pandas `2.2.3`, SciPy `1.13.1`, scikit-learn `1.5.2`, and JupyterLab `4.4.9`. Module imports and `python -m pip check` passed. The DGL CPU wheel targets CPython 3.11 on glibc-based Linux x86-64. The CPU checks establish package behavior in this environment. Numerical equivalence with the historical CUDA stack remains untested. [CPU requirements](requirements-cpu.txt) · [DGL 1.1.3 wheel files](https://pypi.org/project/dgl/1.1.3/#files)

After the environment documentation revision, the CPU requirements passed an offline pip dry run. The ten CPU forward checks and both training notebook defaults passed again. The notebook checks kept training disabled and produced zero experiment files.

## Historical environment evidence and compatibility

| Evidence | Finding |
| --- | --- |
| Author confirmation | Google Colab runtime `2026.07` on an NVIDIA Tesla T4 GPU (16 GB VRAM), with DGL `2.4.0+cu118`, PyTorch `2.3.1+cu118` (CUDA build `11.8`), TorchData `0.8.0`, and RDKit `2024.3.1`. |
| Saved main notebook, cell 4 | Installs DGL from the official PyTorch 2.3/CUDA 11.8 wheel index without a DGL version constraint. It explicitly pins PyTorch, TorchData, and RDKit to the versions above. The cell does not establish which DGL version pip selected. |
| Saved additional notebook, cell 2 | Installs `dgl-2.4.0+cu118-cp312-cp312-manylinux1_x86_64.whl` from a local copy and pins the same PyTorch, TorchData, and RDKit versions. The filename identifies CPython 3.12 on glibc-based Linux x86-64. The author reports that the official download was unavailable for this setup. |
| Saved notebook metadata | Notebook 04 records runtime `2026.07` and GPU type `T4`. The main notebook copy lacks these metadata fields. The published Colab runtime catalog lists Python `3.12.13` and Ubuntu `22.04.5 LTS` for that image. |
| Saved installation output | The supplied review archive's notes record clearing cell outputs and execution counts. Inspection found zero saved outputs in both historical training notebooks and no separate installation log or copy of the wheel. The original pip resolver messages, final installed package list, and wheel hash therefore remain unverified. |

- **Published Colab image.** The GPU image comes with PyTorch `2.11.0+cu128`, TorchData `0.11.0`, TorchVision `0.26.0+cu128`, and TorchAudio `2.11.0+cu128`. Retaining the bundled TorchVision or TorchAudio while changing PyTorch to `2.3.1+cu118` can leave incompatible dependencies. PyTorch's 2.3.1 release pairs it with TorchVision 0.18.1 and TorchAudio 2.3.1. These are published compatibility constraints. The original notebook outputs would be needed to establish the warnings or resolutions seen in those sessions. [Colab runtime catalog](https://research.google.com/colaboratory/runtime-version-faq.html) · [Colab GPU package snapshot](https://raw.githubusercontent.com/googlecolab/backend-info/ec53f93fe44a9cab118dc5451527b18e36e1a643/pip-freeze.gpu.txt) · [PyTorch version matrix](https://pytorch.org/get-started/previous-versions/#v231)
- **DGL and TorchData.** DGL 2.4.0's release notes flag TorchData incompatibility in the context of GraphBolt and record the removal of that dependency. The trainers use DGL heterographs and GraphConv and contain no GraphBolt or TorchData calls. TorchData 0.8.0's package metadata accepts `torch>=2` and lists a CPython 3.12 Linux x86-64 wheel. The historical profile retains the recorded TorchData pin. [DGL 2.4.0 release](https://github.com/dmlc/dgl/releases/tag/v2.4.0) · [TorchData 0.8.0 package metadata](https://pypi.org/pypi/torchdata/0.8.0/json)
- **Wheel availability.** The official DGL index failed to complete TLS from the Windows and WSL validation host on 3 December 2026. Its URL is retained in the pinned install instructions. The historical CUDA install has no local runtime validation, and the additional notebook's saved wheel basename supplies platform information. The official PyTorch CUDA 11.8 index lists a matching CPython 3.12 Linux x86-64 torch wheel. [Official DGL wheel index](https://data.dgl.ai/wheels/torch-2.3/cu118/repo.html) · [PyTorch CUDA 11.8 wheel index](https://download.pytorch.org/whl/cu118/torch/)
- **Device selection.** The recorded T4 reflects the configured runtime. The main notebook's saved `DEVICE_ID = 0` follows its legacy CPU branch. Notebook 04 selects `cuda:0` if CUDA is available. Recover the producing settings or logs to establish the device used per run. [Experimental audit](docs/AUDIT.md)

The two historical installation options use the same package pins. The README calls for checking the resolved packages, Python, and CUDA before a run. [Historical requirements](requirements-colab-cu118.txt) · [Historical setup instructions](README.md#historical-google-colab-environment)

## Actual research inputs

| Check | Result |
| --- | --- |
| Integrity and configuration | Verified the sizes and SHA-256 values of all 58 generated and 45 baseline files on disk. LLM-DDA is detached at `49f4af6cb65a912108d3c2c0644593d6a89df5fc`. All 36 main and eight additional presets resolve to verified inputs and distinct run directories. |
| Dataset and feature loading | Verified four datasets, all 72 dictionaries' dimensions, ID order, finite values, and nonzero vectors, and all eight description coverage combinations. Notebook 02 preflight aligned the upstream GPT-4 and archived GPT-4o descriptions and verified all 16 factorial embedding dictionaries. |
| Graph construction | Checked the primary and auxiliary DDA relations against label matrices for every forward-pass case. Removing three selected positive pairs removed the expected edges in both directions. Verified the similarity edges and in-place feature values produced by legacy Top-15 for all eight primary similarity matrices. |
| Forward pass | Ten cases passed with finite logits of the expected drug × disease shape. These include B graph-only and its disease–protein features, C reference BioBERT, R reference Ada, F updated Small, all four dataset-specific Hybrid presets, C `factorial_reference_small`, and F `factorial_updated_ada`. Each used verified inputs, initialized weights, and zero optimizer steps. |
| README instructions | Verified the archive digest, the extraction command in a fresh temporary directory, the input-check command with relocated assets, the CPU check command, and Jupyter execution from the notebooks directory. |

The historical partition produced the following counts of rows whose selected values differ from a full sort. The validation checks the legacy operation used by the trainers.

| Dataset | Drug similarity rows | Disease similarity rows |
| --- | ---: | ---: |
| B | 267 of 269 | 598 of 598 |
| C | 662 of 663 | 409 of 409 |
| F | 593 of 593 | 313 of 313 |
| R | 894 of 894 | 452 of 454 |

The previous source bundle reported historical-code parity for six CPU fixture cases. The ten cases above use the supplied research archive and the pinned upstream inputs. PyTorch emitted a performance warning about converting BioBERT arrays to tensors in the legacy loader. All cases completed using that loader. [Experimental audit](docs/AUDIT.md)

## Notebook and synthetic checks

- All five notebooks passed schema validation. Both experimental modules, the validation script, and all 34 notebook code cells compiled. The five notebooks ran to completion in Jupyter with their saved defaults, the API key unset, and outbound socket calls blocked in the kernels. The defaults produced zero experiment files.
- All seven returned metrics agreed to `1e-12` absolute and relative tolerance across the original main, factorial, and statistical routines and the sorted-count statistical implementation. The nine fixtures included random scores, ties, and constant scores. Synthetic split checks confirmed coverage and class balance across five folds.
- The statistical input checks accepted valid synthetic scores and matching fold assignments. They rejected an invalid shape, out-of-range probabilities, nonfinite scores, and mismatched fold assignments. These fixtures are separate from the historical inputs.
- Notebook 05 ran with the actual label matrices and an empty local archive. It reported four blocked C/F runs and produced zero paired results. The statistical guide matches the revision 17 Table 9 values, which remain manuscript-reported. [Statistical analysis guide](docs/STATISTICAL_ANALYSIS.md)

All five notebooks' executable cells and both scientific Python modules match the original package. The training notebooks have revised Markdown setup notes. Validation used zero paid API requests and zero training steps. [Changelog](CHANGELOG.md)

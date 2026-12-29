# TargetCall

TargetCall is the first pre-basecalling filter that is applicable to a wide range of use cases. TargetCall’s key idea is to quickly filter out off-target reads (i.e., reads that are dissimilar to the target reference.) before the basecalling step to eliminate the wasted computation in basecalling. TargetCall is based on ONT basecaller Bonito.

## Prerequisites

A minimap2 binary is bundled at [`tools/minimap2`](./tools/minimap2) (v2.24) and is used automatically by `targetcall.py`. Alternatively, install [Minimap2 (v2.24)](https://github.com/lh3/minimap2/releases/tag/v2.24) and put it on your `PATH`.

## Installation
TargetCall is tested on Linux with conda version 4.7.12.

```bash
$ git clone https://github.com/CMU-SAFARI/TargetCall
$ cd TargetCall
$ conda create --name targetcall python=3.8.10
$ conda activate targetcall
(targetcall) $ pip install --upgrade pip
(targetcall) $ pip install -r requirements.txt
```

You may need to use requirements-cuda111.txt or requirements-cuda113.txt depending on your cuda version.

## Usage

```bash
$ python targetcall.py sample_data/fast5/ sample_data/Monkeypox_virus.fasta TINYX011 sample_data/
```
This will create the following files under sample_data/
- output.fasta: contains noisy basecalled reads of fast5 files using model TINYX011
- output.sam: contains alignment of noisy reads to Monkeypox_virus reference.
- readids.txt: the read IDs of reads that are accepted by the filter.
- output_summary.tsv: per-read summary produced by the basecaller.

Read IDs can be used as an input to Bonito for basecalling only the reads that are accepted by the filter using the --read-ids option.

## Repository layout

The source files live at the repository root; only data directories are nested.

```
targetcall.py           end-to-end filtering pipeline
bonito.py               basecaller CLI entry point (`python -m bonito`)
basecaller.py           basecalling and CTC decoding
inference.py            model registry and loaders
default.py, tinyx*.py   explicit per-model networks
pure_mixer.py           Pure INT8 MLP-Mixer v2 for CPU inference
util.py, bio.py, ...    basecalling support modules
convert_legacy.py       converts original checkpoints to flattened weights
checkpoints/            model weights
docs/                   Geneva exhibition posters, report, slides and power test
sample_data/            example reads and reference
tools/minimap2          bundled aligner
```

## Provided Models

All models are stored under `checkpoints/`.

| Model Name  | Model Name in the Paper | # of Parameters  | Basecalling Accuracy |
| ------------- | ------------- | ------------- | ------------- |
| default  | Bonito  | 9739K  | 94.60%  |
| TINYX0111  | LC-Main*2  | 565K  | 90.91%  |
| TINYX011  | LC-Main  | 292K  | 89.75%  |
| TINYX01  | LC-Main/2  | 146K  | 86.83%  |
| TINYX2  | LC-Main/4 | 52K  | 80.82%  |
| TINYX3  | LC-Main/8  | 21K  | 70.42%  |

## Standalone inference models

Each network lives in its own PyTorch module and returns NDWC probabilities
`[batch, 1, time, 5]` after softmax. The convolutional models define their
layers explicitly. The Pure INT8 Mixer uses shifted windows and quantized
linear layers. All models can run independently of the basecaller and TOML files.

| File | Class | Model name |
| --- | --- | --- |
| `default.py` | `DefaultModel` | `default` |
| `tinyx0111.py` | `TinyX0111Model` | `TINYX0111` |
| `tinyx011.py` | `TinyX011Model` | `TINYX011` |
| `pure_mixer.py` | `PureMLPMixerINT8` | `TINYX011_PURE_MIXER_INT8` |
| `tinyx01.py` | `TinyX01Model` | `TINYX01` |
| `tinyx2.py` | `TinyX2Model` | `TINYX2` |
| `tinyx3.py` | `TinyX3Model` | `TINYX3` |

### Requirements

Only `torch` is required to build a model and run a forward pass. Decoding a
sequence additionally requires `fast_ctc_decode` (installed by
`requirements.txt`).

### Quick start

```python
import torch

from inference import load_model

model = load_model(
    "TINYX011",
    "checkpoints/TINYX011.pt",
    device="cpu",
)

signal = torch.randn(1, 1, 1, 4000)
with torch.no_grad():
    probabilities = model(signal)
```

- Input layout: `[batch, 1, 1, samples]` (NCHW with a singleton height).
- Output layout: `[batch, 1, time, 5]` softmax probabilities (NDWC, class last),
  where `time = (samples - 1) // stride + 1` and `stride` is `3`.
- Calling `load_model("TINYX011")` without a path defaults to
  `checkpoints/TINYX011.pt`.

### Pure INT8 MLP-Mixer v2

`load_model("TINYX011_PURE_MIXER_INT8")` loads the bundled
[`weights_2.tar`](checkpoints/TINYX011_PURE_MIXER_INT8/weights_2.tar) directly.
Keep the packed weights and quantization metadata intact by skipping
`convert_legacy.py` for this model.

```python
import torch
from inference import load_model

model = load_model("TINYX011_PURE_MIXER_INT8", device="cpu")
with torch.no_grad():
    probabilities = model(torch.randn(2, 1, 1, 3996))
assert probabilities.shape == (2, 1, 1332, 5)
```

The model uses 50 quantized linear layers and requires CPU INT8 kernels.
For the CLI, select `--device cpu`. The basecaller recognizes the checkpoint
directory or `--modeltype pure-mixer-int8` and defaults to 3,996 samples per
chunk, 498 samples of overlap and a batch size of 32. Software inference was
checked against the `main` checkpoint on PyTorch 2.1.2. The RHB-Lite deployment
artifacts below apply to `tinyx3_ivfs` only.

### Building a model without weights

```python
from inference import create_model

model = create_model("TINYX3")
```

`create_model` raises `ValueError` for unknown names.

### Convolutional model weights

Each model is its own class with its own flat layer names, so it loads a
flattened `state_dict` whose keys match `model.state_dict()`. Original
checkpoints store convolution weights as 3D tensors; they get the singleton
height dimension added automatically. Convert the bundled TargetCall
checkpoints once with:

```bash
python -m convert_legacy TINYX011 checkpoints/TINYX011/weights_1.tar
# writes checkpoints/TINYX011.pt
```

Then load the flattened file:

```python
from inference import create_model, load_weights

model = create_model("TINYX011")
load_weights(model, "checkpoints/TINYX011.pt")
```

`load_weights` also accepts an in-memory state dict. Checkpoints wrapped in a
`state_dict` or `model_state_dict` mapping, and keys prefixed with `module.`,
are unwrapped automatically. Pass `strict=False` to allow extra keys.

The basecalling adapter (`util.load_model`) still understands the bundled `.tar`
checkpoints and converts them on the fly, so no manual step is needed when
running the basecaller.

### Model attributes

Each model exposes the metadata needed for basecalling:

- `model.alphabet` — output labels, i.e. `["N", "A", "C", "G", "T"]`.
- `model.stride` — number of input samples per output time step (`3`).
- `model.features` — number of channels feeding the decoder.
- `model.qscale` / `model.qbias` — qscore scaling used during decoding
  (`1.0` and `0.0` for the provided models).

### Decoding

The models return probabilities. Turn them into a sequence with
`fast_ctc_decode` directly, or with the same helper the basecaller uses:

```python
from basecaller import ctc_decode

scores = probabilities[0, 0]  # [time, 5] probabilities
sequence = ctc_decode(
    scores,
    model.alphabet,
    model.qscale,
    model.qbias,
    beamsize=5,
)
```

Use `beamsize=1, qscores=True, return_path=True` for Viterbi decoding with a
quality string and move path.

### Using it through the basecaller CLI

The application path (`bonito basecaller`) loads the same classes:

```bash
python -m bonito basecaller checkpoints/TINYX011 reads/ \
    --modeltype tinynoskipx011 --device cuda:0 --batchsize 3200
```

`--modeltype` maps to the standalone classes as `default`, `tinynoskipx0111`,
`tinynoskipx011`, `pure-mixer-int8`, `tinynoskipx01`, `tinynoskipx2`, and `tinynoskipx3`.

## ACCESS IVFS / RHB-Lite deployment

`tinyx3_ivfs` uses folded inputs `[1,1,3,1334]` and emits probabilities
`[1,1,1334,5]`. The deployment ONNX files use RHB-Lite **divisor scales**,
symmetric int8 weights/activations, and explicitly configured int16 bias.
The q8 file uses p99.5 ranges calibrated on vectors 000–039; 040–049 are held out.

See [the quantization workflow](experiments/cascade_train/QUANT_V2.md) for the
chip test handoff, dependencies, artifact regeneration and TargetCall reference tests.
The workflow runs independently of ACModelSight and requires no quantizer changes.
End-to-end agreement with the unmodified quantizer and hardware is not verified.
Boundary golden outputs and full integer-pipeline outputs are distinct artifacts.

### Documentation and Geneva exhibition materials

- [ACCESS-Seq-Geneva-Original-Layout.pdf](docs/geneva-exhibition/ACCESS-Seq-Geneva-Original-Layout.pdf) — Geneva exhibition poster layout (editable `.vectorcraft` source in `docs/geneva-exhibition/`)
- [ACCESS-Seq-Technical-Report.pdf](docs/ACCESS-Seq-Technical-Report.pdf) — ACCESS-Seq technical report
- [ACCESS-Seq-Jetson-Energy.pptx](docs/ACCESS-Seq-Jetson-Energy.pptx) — ACCESS-Seq vs. NVIDIA Jetson energy comparison slides
- [IVFS_PowerTest.pdf](docs/IVFS_PowerTest.pdf) — IVFS core silicon power measurements

# <a name="cite"></a>Citing TargetCall

 TargetCall is described and evaluated in the following paper. If you find the repository and the code useful, please cite:

> Meryem Banu Cavlak, Gagandeep Singh, Mohammed Alser, Can Firtina, Joël Lindegger, 
> Mohammad Sadrosadati, Nika Mansouri Ghiasi, Can Alkan, and Onur Mutlu,
> ["TargetCall: Eliminating the Wasted Computation in Basecalling via Pre-Basecalling Filtering,"](https://arxiv.org/abs/2212.04953)
> *arXiv* (2022). [DOI](https://doi.org/10.48550/arXiv.2212.04953)


BIB:

```bibtex
@article{cavlak_targetcall_2022,
  title = {{TargetCall: Eliminating the Wasted Computation in Basecalling via Pre-Basecalling Filtering}},
  url = {https://doi.org/10.48550/arXiv.2212.04953},
  journal = {arXiv},
  author = {Cavlak, Meryem Banu and Singh, Gagandeep and Alser, Mohammed and Firtina, Can and Lindegger, Joël and Sadrosadati, Mohammad and Ghiasi, Nika Mansouri and Alkan, Can and Mutlu, Onur},
  year = {2022},
  month = dec,
}
```

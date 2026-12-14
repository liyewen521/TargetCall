# TargetCall

TargetCall is the first pre-basecalling filter that is applicable to a wide range of use cases. TargetCall’s key idea is to quickly filter out off-target reads (i.e., reads that are dissimilar to the target reference.) before the basecalling step to eliminate the wasted computation in basecalling. TargetCall is based on ONT basecaller Bonito.

## Prerequisites

TargetCall requires minimap2 to be installed. Minimap2 can be installed via [Minimap2 (v2.24)](https://github.com/lh3/minimap2/releases/tag/v2.24)

## Installation
TargetCall is tested on Linux with conda version 4.7.12.

```bash
$ git clone https://github.com/CMU-SAFARI/TargetCall
$ cd TargetCall
$ conda create --name targetcall python=3.8.10
$ conda activate targetcall
(targetcall) $ pip install --upgrade pip
(targetcall) $ pip install -r requirements.txt
(targetcall) $ python setup.py develop
```

You may need to use requirements-cuda111.txt or requirements-cuda113.txt depending on your cuda version.

## Usage

```bash
$ cd src
$ python targetcall.py ../sample_data/fast5/ ../sample_data/Monkeypox_virus.fasta TINYX011 ../sample_data/
```
This will create three output files under ../sample_data/
- output.fasta: contains noisy basecalled reads of fast5 files using model TINYX011
- output.sam: contains alignment of noisy reads to Monkeypox_virus reference.
- readids.txt: the read IDs of reads that are accepted by the filter.

Read IDs can be used as an input to Bonito for basecalling only the reads that are accepted by the filter using the --read-ids option.

## Provided Models

You can find all models listed under bonito/models/.

| Model Name  | Model Name in the Paper | # of Parameters  | Basecalling Accuracy |
| ------------- | ------------- | ------------- | ------------- |
| default  | Bonito  | 9739K  | 94.60%  |
| TINYX0111  | LC-Main*2  | 565K  | 90.91%  |
| TINYX011  | LC-Main  | 292K  | 89.75%  |
| TINYX01  | LC-Main/2  | 146K  | 86.83%  |
| TINYX2  | LC-Main/4 | 52K  | 80.82%  |
| TINYX3  | LC-Main/8  | 21K  | 70.42%  |

### Pure MLP-Mixer with INT8 linear layers

`TINYX011_PURE_MIXER_INT8` projects each group of three signal samples to a 96-channel token. Its 12 blocks use a two-layer time MLP across 32-token windows, alternating a 16-token shift, and a two-layer channel MLP at each token. All 50 linear layers, including the patch projection and CTC projection, use INT8 weights and activations with INT32 accumulation. Batch normalization is folded into linear layers, ReLU clamps the activation codes, and power-of-two scales allow shift-based requantization. The model uses 395.91M MACs per 3,996-sample chunk, including padded windows.

```bash
OMP_NUM_THREADS=4 bonito basecaller TINYX011_PURE_MIXER_INT8 /path/to/reads --device cpu
```

The loader reads the model type from the bundled configuration and automatically selects the fine-tuned `weights_2.tar`, the only Pure INT8 checkpoint included on `main`. The original checkpoint used in the comparison below remains on `geneva-innovation`. We tested CPU inference with PyTorch 2.1.2.

#### Pure INT8 fine-tuning with reference labels

We evaluated both checkpoints on 384 held-out HG002 R9.4 human reads (26,943 chunks). The filtering pilot used odd-numbered autosomes of GRCh38 as proxy targets. Checkpoint 1 kept 139 of 151 targets and 0 of 156 background reads. Checkpoint 2 kept 146 of 151 targets and 4 of 156 background reads.

The two Pure INT8 checkpoints aligned 288 reads to the same locus. Mean identity rose from 80.63% to 83.54%, a gain of 2.91 percentage points (95% paired bootstrap interval 2.80–3.02, 10,000 resamples). Checkpoint 2 improved identity on 285 of those reads. We used full-read decisions on the 307 reads with confident reference labels, including 151 targets and 156 background reads.

#### Software timing and IVFS power replay

**Host measurements.** We repeated the 384-read test above with checkpoint 2. Screening admitted 154 reads (11,425 of 26,943 chunks), including 146 targets, four off-target reads and four without a confident label. The `default` basecaller produced identical sequences for all 154 reads with and without screening. The full path admits every target by definition.

| Host path | Stage times | Input reads/s |
| --- | --- | ---: |
| Full decoding | 165.38 s | 2.32 |
| Pure INT8 screening, then full decoding of accepted reads | 44.96 s + 69.02 s | 3.37 |

These rates use the sum of separately timed stages from one run on a shared server. We used 16 CPU threads on a Xeon Platinum 8592+ for oneDNN INT8 inference (batch 32) and an H20 for FP16 full decoding (batch 64). Times include beam decoding, FASTA output and the screening path's Minimap2 panel lookup including index loading. They exclude FAST5 preprocessing, model loading, warm-up, index construction and whole-genome labeling.

**Modeled IVFS core.** [IVFS_PowerTest.pdf](documentation/IVFS_PowerTest.pdf) gives idle and loaded core power of 0.217/0.699 W at 0.756 V and 512.5 MHz, and 0.130/0.992 W at 0.803 V and 587.5 MHz. The test does not specify the workload or utilization. The estimates below use modeled cycles on one core, independent of host timings.

| Replay policy | Targets admitted in software | Modeled input reads/s | Batches over 8 s | Modeled mJ per input read |
| --- | ---: | ---: | ---: | ---: |
| Full decoding at 587.5 MHz | 151/151 | 1.967 | 12/24 | 410.39 |
| Screening and accepted-read decoding at 587.5 MHz | 146/151 | 1.996 | 1/24 | 226.20 |
| Screening and accepted-read decoding at 512.5 MHz | 146/151 | 1.984 | 2/24 | 212.96 |
| Screening and accepted-read decoding with adaptive IVFS | 146/151 | 1.996 | 1/24 | 198.21 |

Run `python test/analysis/ivfs_replay.py` to reproduce the estimates from the stored chunk counts. We simulated 16 reads arriving every 8 s in filename order. Throughput divides 384 by each policy's completion time and includes waiting for arrivals. All policies accrue energy for the same 195.25 s, including idle time and queue drain.

The adaptive policy uses the low point when a stage fits before the next batch, reserving worst-case decoder time while screening. It returns to the high point for its lower measured idle power. Each of 76 transitions costs an assumed 10 µs at 0.992 W. At 2 input reads/s it saves 12.4% versus fixed high and 6.9% versus fixed low. At `--rate 3` it uses 203.61 mJ/read versus 200.59 at fixed low, with six late batches versus ten.

The model assumes a 64×64 array, channel-parallel grouped convolutions and one MAC per active lane per cycle. Screening and full decoding take an estimated 231,120 and 3,780,216 cycles per chunk. Active power interpolates between idle and load using `0.3 + 0.7 × array utilization`. Both networks would need compatible integer implementations. The full model's weights exceed 4.5 MB of SRAM. The estimates omit memory traffic, host work, CTC decoding, alignment and I/O. Integrated chip throughput and system energy remain unmeasured.

The [ACCESS-Seq and NVIDIA Jetson slides](documentation/ACCESS-Seq-Jetson-Energy.pptx) compare modeled core energy at 10%, 1% and 0.1% target prevalence with published Jetson Xavier NX device measurements. The different power measurement boundaries limit these ratios to rough estimates.

The [Geneva poster](ACCESS-Seq-Geneva-Poster.pdf) and [technical report](ACCESS-Seq-Technical-Report.pdf) describe an earlier progressive screening study, separate from the Pure INT8 pilot above.

## Reproducing the results in the paper

We explain how to reproduce the results we show in the TargetCall paper in the [test directory](./test/).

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

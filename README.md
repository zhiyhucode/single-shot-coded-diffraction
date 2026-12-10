# Single-Shot Coded Diffraction Phase Retrieval

Code to reproduce the reconstruction results of the paper *Single-Shot Coded Diffraction Phase Retrieval*: Figs. 2, 3, 4, 5 and 8 and Table II.

## Installation

The environment is pinned in `uv.lock` (Python 3.13, DeepInverse at a fixed commit) with two versions of PyTorch:

```bash
uv sync                                    # PyTorch 2.6 with CUDA 12.4
uv sync --no-default-groups --group cu130  # PyTorch 2.14 with CUDA 13.0
```

PyTorch 2.6 runs on NVIDIA GPUs up to the Hopper generation, for example RTX 3090, A100, H100 and H200. PyTorch 2.14 also runs on Blackwell GPUs, for example B200, B300 and RTX 5090, and needs an NVIDIA driver of version 580 or newer. With PyTorch 2.14, give the same two options to every `uv run` command, for example `uv run --no-default-groups --group cu130 python main.py fig8`; without them, `uv run` installs PyTorch 2.6 again.

## Data

The simulations (Figs. 2, 3 and 4) need no data. The experimental results (Figs. 5 and 8, Table II) use the measurements published on Zenodo (DOI: [10.5281/zenodo.25014629](https://doi.org/10.5281/zenodo.25014629)). `main.py` downloads and extracts them into `data/` on first use. The record has one folder per experiment:

| Folder | Experiment |
|---|---|
| `brno/` | 530 images of the Brno quantitative phase imaging dataset (Table II, Fig. 5(b)) |
| `test_signals/` | the five test signals of Fig. 5(a) |
| `pattern_choice/` | the Shepp-Logan image with the six diffuser patterns of Fig. 8 |

Each array is one TIFF file, with the data type of the measurement or computation: 16-bit integers for the camera frames, 32- or 64-bit floating point for the phases. Each folder contains:

| Item | Content |
|---|---|
| `signals/` | the phases displayed on the SLM, one file per signal |
| `masks/` | the phases of the diffuser patterns displayed on the SLM, one file per pattern |
| `measurements/` | the camera frames, one file per signal (in `pattern_choice/`, one per diffuser pattern) |
| `instrument_phase.tif` | the calibrated phase of the optical system on the grid of the model |
| `calibration.json` | the shift between the camera grid and the grid of the model (in `pattern_choice/`, one per diffuser pattern) |

`brno/frames.json` lists the frames, the two captures excluded from Table II (the SLM displayed nothing during these exposures) and the five frames of Fig. 5(b).

The phases of `brno/signals/` are derived from the dataset of Vičar et al. (DOI: 10.5281/zenodo.5153251, CC BY 4.0): each phase image is clipped to the range from 0 to its 99.5th percentile, divided by its maximum and mapped to [0, π].

Pretrained weights are downloaded on first use: DRUNet, GS-DRUNet and EPLL from DeepInverse, DnCNN from the KAIR release. The MFoE weights of Ducotterd et al. are included in `weights/` (MIT license).

## Usage

```bash
uv run python main.py fig2
uv run python main.py fig3
uv run python main.py fig4
uv run python main.py fig5
uv run python main.py fig8
uv run python main.py table2
```

Results are written to `results/`, figures to `results/figures/`. Each run is skipped when its output exists, so an interrupted command resumes where it stopped.

Fig. 4 and Table II are long. They can be split into shards that run in parallel and then combined by a final call without `--n-shards`:

```bash
uv run python main.py table2 --shard 0 --n-shards 8
...
uv run python main.py table2
```

Options for a quicker partial check: `--ratios` and `--seeds` for Fig. 4, `--frameworks` and `--frames` for Table II.

The numerical results depend slightly on the GPU type and the PyTorch version. On the GPU type and with the PyTorch version given for each result in `main.py`, the results equal those of the paper, except for small run-to-run variations in a few frames of Table II.

## Citation

```bibtex
@misc{hu2026singleshot,
  title         = {Single-Shot Coded Diffraction Phase Retrieval},
  author        = {Hu, Zhiyuan and Baek, YoonSeok and Tachella, Juli{\'a}n and Gigan, Sylvain and Unser, Michael and Dong, Jonathan},
  year          = {2026},
  eprint        = {2610.17064},
  archivePrefix = {arXiv},
  primaryClass  = {physics.optics},
  doi           = {10.48550/arXiv.2610.17064}
}
```

The data are cited as:

```bibtex
@misc{hu2026data,
  title     = {Single-Shot Coded Diffraction Phase Retrieval},
  author    = {Hu, Zhiyuan and Baek, YoonSeok},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25014629}
}
```

## License

BSD 3-Clause License, see `LICENSE`. The fonts in `cdp/fonts` are under the GUST Font License, the MFoE code in `cdp/mfoe` and its weights under the MIT license of their authors.

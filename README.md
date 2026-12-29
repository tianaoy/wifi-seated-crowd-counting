# Counting seated crowds with Wi-Fi

This package supports *Counting Seated Crowds With Wi-Fi: Antenna Differences and Feature Transfer*. It covers counting in a hall (A, 1–33 people) and a conference room (B, 1–16 people), plus a separate occupancy study in three rooms. Each counting model was fitted and tested in the same deployment.

This repository contains source code, model configurations and experiment documentation. Recordings, split manifests, predictions, signal summaries and trained weights are held separately. You can check the implementation using synthetic inputs. Reproducing manuscript values requires the original evaluation inputs.

## Check the code without recordings

Run from the repository root. The environment includes NumPy, plotting and recording I/O.

```sh
conda env create -f environment.yml
conda activate seated-count-replay
python verify.py
```

Three CPU tests check the window clock, probability validation and paired bootstrap draws. Four tests that need the paper inputs are skipped on a fresh clone. To check model shapes, losses and gradients with synthetic inputs, install PyTorch and torchvision as described in the [experiment guide](docs/experiments.md) and run `python check_models.py`.

## Recalculate the paper results with separate inputs

The commands below require the complete `results/` and `splits/` directories described in the guide. Run them only if you have access to those inputs. Keep the directories outside version control.

```sh
python reproduce.py
python verify.py
python plot_results.py
```

The commands write derived files under `output/`. The first plot may take longer while Matplotlib builds its font cache.

| Output | Interpretation |
| --- | --- |
| `tables.csv` | Numerical cells of Tables IV–XVII in reading order. Columns count numeric entries only. An interval has its own record. A detection/false-alarm pair occupies two entries. |
| `counting.csv`, `signals.csv`, `teacher.csv` | Window and recording errors, signal summaries, and teacher controls. |
| `intervals.csv`, `holm.csv` | All 80 printed interval occurrences, including repeated statements, and the six primary MAE comparisons. |
| `v_d1_weighting_comparison.csv` | Eight MAE differences and 95% intervals for Section V-D1. |
| `epochs.csv`, `paired_folds.csv` | The lower median of ten development choices per family and paired count contrasts across the two folds. |
| `first_evaluation.csv` | The earlier occupancy evaluation on its own 2 s grid, reconstructed from per-recording counts. |
| `occupancy.csv`, `scores.csv` | Room scores, aggregate balanced accuracy and individual occupancy decisions for 48 retrospective conditions. |
| `figure3.*`, `figure4.*` | Scatter plots, score histories and detection rates in PDF and PNG. |

The numerical replay reads predictions, recording summaries and ordered contrast definitions. Only the checks read the reference values in `results/*_targets.csv` and `results/v_d1_weighting_comparison.csv`. The interval targets and computed intervals follow the same order. These checks establish agreement at the displayed precision. Model development used earlier results from the same test recordings. The tests of the six contrasts are exploratory.

### Weighting in Section V-D1

The MAE differences in Section V-D1 (joint initialization minus training from scratch) use equal recording weights for the full count range and equal window weights after excluding the one-person recording. To assess the effect of that exclusion, compare rows with the same weighting within each room.

`python reproduce.py` computes both weightings from predictions. In `output/v_d1_weighting_comparison.csv`, `estimate_in_V_D1` and `interval_in_V_D1` identify the four estimates and two intervals printed in the manuscript. The other entries are sensitivity checks.

### Related work by the authors

The conference paper *Dual-View Wi-Fi-Based Seated Crowd Counting with Separate CSI Magnitudes* (accepted at CNML 2027) shares the hall recordings, partition and reference errors with the journal manuscript. This package follows the journal tables. It does not provide a separate reproduction of every conference analysis.

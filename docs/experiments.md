# Inputs, estimation and training

These inputs underlie the journal results summarized in release v1.0.0. The repository includes the model configurations in `configs/`. The evaluation and training inputs listed below are held separately.

| Task | Required inputs beyond the repository |
| --- | --- |
| Counting preparation and training | The counting HDF5 files, `splits/recordings.csv`, `splits/windows.csv` and any initialization checkpoints. |
| Occupancy training | The occupancy HDF5 files, `splits/occupancy.csv` and a trained counter. |
| Numerical replay | The three split manifests and the separate `results/` directory containing condition and contrast definitions, prediction arrays, teacher errors, signal summaries, development records and occupancy inputs. |
| Paper checks | Replay inputs plus the reference files `table_targets.csv`, `interval_targets.csv` and `v_d1_weighting_comparison.csv` under `results/`. |

## Counting

The main fits reserve monitoring windows within the training recordings. Test windows come from separate recordings. The window counts below include overlap and should not be interpreted as numbers of independent observations.

| Deployment | People | Training recordings | Update windows | Monitor windows | Test recordings | Test windows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Hall (A) | 1–33 | 33 | 2,336 | 429 | 33 | 487 |
| Conference room (B) | 1–16 | 31 | 2,777 | 403 | 16 | 302 |

In the two conference-room development folds, 16 complete recordings supply the training windows and 15 supply validation windows in each fold. The training totals of 1,510 and 1,792 each include 208 windows reserved for monitoring during the main fits. Both folds include the same 122 eight-person windows for training. Counting those windows once gives 3,180 distinct windows, equal to 2,777 update windows plus 403 monitoring windows in the final fit.

### Reading the reported values

Counting MAE is measured in people. The suffix `pct` marks percentages. Table VIII uses the units listed below for its original condition keys. For each difference, subtract the second condition from the first. In the interval file, `window` gives equal weight to windows and `macro` gives equal weight to recordings. The two-fold comparisons pair the folds by count. Reported differences were calculated before rounding.

- Tables IV–VI use `teacher` for joint initialization. In Table VI, `representation` compares separate magnitudes with the raw mean, `initialization` compares joint initialization with scratch, and `count_labels` compares joint initialization with count-label pretraining for the BiGRU.
- Table VIII gives equal weight to each count in the indicated range. For each condition the four measures identify the deployment and partition.

  | Table VIII condition | Unit | People |
  | --- | --- | --- |
  | `mean_shape_rms_db` | dB | 2–16 |
  | `complex_scalar_residual` | % | 2–16 |
  | `second_mode_fraction` | % | 1–16 |
  | `removed_temporal_fraction` | % | 1–16 |

- In Table IX, `B` in the condition column denotes joint initialization with gradient balancing. A prefix of `B_` in the measure column denotes the conference room.
- Table X uses `I`, `G` and `T` for the CNN, BiGRU and Transformer teachers. Table XI compares the full normalized magnitude difference with its removal. Table XII gives fold averages.
- Table XV uses three bits in the order sampler, ordinal supervision and masking. Table XVI uses `p` for ImageNet initialization and `c` for color jitter. A value of 1 enables a component.
- Table XVII identifies the counter by deployment and model, then gives the history in seconds and the pooling rule. The room 2 counts use 37 one-person decisions and 19 empty-room decisions.

### Reading the intervals

The `estimate` column gives the MAE or signed MAE contrast in people, using the same estimator as the interval. Table IV gives an MAE for each system. The remaining entries are differences or interactions. A repeated interval has a separate row for each occurrence. The `unit` column identifies what is resampled, independently of the weighting used for MAE.

- `member macro` averages recording-level MAEs with equal recording weights for each seed, then averages over seeds.
- `two-fold macro` averages the two held-out recording errors at each count and gives equal weight to the 15 shared validation counts. For `paired count`, each bootstrap draw resamples those counts with replacement using the same indices across compared methods.
- `Gm` is the matched BiGRU frequency module. The two permutation rows measure the change from its unpermuted scratch-trained version.
- In Section V-D1 the full-range estimates use equal recording weights. The estimates after excluding the one-person recording use equal window weights. Comparisons that isolate the effect of exclusion require a common weighting rule.

### Input conventions

Each recording key refers to a single source file. The `count` field gives the number of people. `splits/windows.csv` gives zero-based, half-open packet bounds both within a segment and within the file. Each recording has one deployment and one purpose. Short independent test recordings are held out. The conference-room test source at eight people uses only the designated final 60 seconds after trimming. Its other segments are excluded.

For fitting, the last 60 seconds of each retained training recording are reserved for monitoring. Time boundaries fall on discrete packets. An 8 s window starts every 4 s as long as its nominal end fits within the available timestamps. A packet at the end time is included. The two development folds use complete recordings and hence include the monitor segments. The sole eight-person training source is shared by both training folds. Each validation fold contains 15 other counts. `development.csv` retains the best epoch and validation error per fold and training seed. The lower median gives 48 CNN epochs and 49 encoder epochs. Hall schedules use 100 epochs.

In `results/conditions.json` each condition refers to one array file. Identical aligned probabilities can share a file. Counting probabilities have shape (5, windows, classes) and class zero represents one person. The seeds are 42, 123, 456, 789 and 1024. Average probabilities before taking the most probable class. Mean member error instead averages the five errors. The recording rank in `bootstrap_order` preserves the original sampling order independently of the public key.

- `G` and `T` denote BiGRU and Transformer. `R`, `D`, `F`, `J` denote scratch, label, feature and joint initialization. Table IX additionally includes probability-only initialization (L) and balanced gradients (B).
- `raw_mean` averages magnitudes before normalization. `none` averages the normalized channels. `mean_only` retains the temporal mean of the half-difference and `temporal_only` retains the residual. `full` retains both.
- With all three training components enabled, Table XV uses the reference BiGRU.
- For Table VIII average recordings at each count, then weight counts equally. For Table X average the per-recording absolute errors at counts 2–33 for each seed and teacher pairing. Those inputs support error summaries only.

## Intervals

For Section V-D1, equal recording weights give each recording's mean absolute error (MAE) the same weight. Equal window weights give each window the same weight, so a recording contributes in proportion to its window count. The contrast is the joint initialization MAE minus the scratch MAE in people, averaged across the two encoders and two input representations. Negative values favor joint initialization. Both estimates use the same paired recording draws within a room and count range. Each range starts at seed 20260825. The replay computes all eight results before selecting the two printed intervals for `intervals.csv`.

Each interval uses 20,000 draws with replacement and percentile endpoints at 2.5% and 97.5%. The per-system and pairwise intervals use seeds 20260825 and 20260820 respectively. The ordered arrays in `weights.json` preserve the summation order. Rounding intermediate values or permuting additions can change whether a contrast is exactly zero. The empirical two-sided p-value counts zero in both tails and adds one to each tail count and denominator before doubling the smaller tail. Apply Holm adjustment to the six window-MAE contrasts together.

The initialization study in Tables XI and XII uses one generator seeded with 20261015. The two-fold comparison averages the two results for each count first and resamples counts, preserving the pairing. Its reported differences are feature-only minus label initialization. Frequency permutation uses one stream seeded with 20261016 for the full set and then counts 2–33. The CNN comparison uses 20260909.

## Occupancy

The separate occupancy evaluation has three states, empty, one person and two people. `first_evaluation.csv` contains summary counts for 761 scored decisions per early detector. For the later evaluation, the five head seeds 42–46 correspond to the five counter seeds in order. Each of the 30 files has 386 rows with class probabilities in the order 0, 1, 2. `decisions.csv` gives their positions, rooms, labels, segment IDs, endpoint seconds and the 10 Hz offset of the 30 s input. Relative time is measured from the first packet.

For each model, average the five distributions, then take one minus the probability of an empty room. Decisions are 4 s apart. Sample scores at 8 s intervals within a continuous history, checking all intervening 4 s grid points. The common 260 endpoints have a complete 64 s history. Apply the latest, mean, maximum and top-two mean rules at both history lengths with threshold 0.5. Room balanced accuracy weights empty specificity by 1/2 and each occupied recall by 1/4. The reported aggregate weights the three rooms equally. Repeated decisions from the same recording are dependent.

## Optional fitting

Install PyTorch 2.3.1 and torchvision 0.18.1 in addition to the replay environment. The offline model check uses random weights and synthetic inputs. It verifies shapes, forward passes, losses, gradients and stem compatibility.

```sh
python check_models.py
```

The following examples require authorized HDF5 files named after the recording keys, such as `R001.h5`. They illustrate new fits. The individual training jobs have not been repeated with this package. The original data loader, device, software build and random-number consumption can affect the resulting weights. Replaying saved outputs is the way to check the published values. No end-to-end training time was measured for this package.

Each file contains phase and magnitude in (packet, receive antenna, spatial stream, subcarrier) order with dimensions (T, 2, 1, 245). Counting prefers `timestamp_us`, falling back to `timestamp_ns`. Occupancy uses `timestamp_ns` to avoid hardware counter rollover. Use the original corrected timestamps. The count preparation command writes paired images, interpolated tensors and raw-mean inputs. Provide a new output directory with several GB available. A fresh CNN fit requests the torchvision ResNet-18 ImageNet-1K V1 weights.

```sh
python counting_data.py data/counting cache
python train.py cache A cnn image.pt --seed 42
python train.py cache A stem stem.pt --initialize image.pt --seed 42
python train.py cache A bigru encoder.pt --initialize stem.pt --seed 42
python train.py cache A transformer attention.pt --initialize stem.pt --seed 42
python train.py cache A bigru test.npz --evaluate encoder.pt --seed 42
python train_occupancy.py data/occupancy A bigru encoder.pt head42.npz --seed 42
```

Use a distinct checkpoint name for each deployment and seed. For scratch training omit the encoder's initialization argument. For the stem select `--objective feature` with a teacher or `--objective labels` without one. The encoder accepts `--component raw_mean`, `none`, `mean_only`, `temporal_only` or `full`. Occupancy fitting expects separate magnitudes, the complete occupancy split, a reference counter checkpoint, and a head seed in 42–46. It selects the lowest development negative log likelihood over 60 epochs. The short-only model keeps the long-feature dimensions and supplies zeros in those positions.

Training commands cover the reference pipeline and selected controls. The other ablations, cross-validation, signal summaries and earlier occupancy detectors require saved outputs for numerical replay. Their complete training and raw signal extraction workflows are outside these commands. The replay of Figures 3 and 4 uses the same data with portable fonts and layout. Deployment photographs and the framework diagram are excluded.

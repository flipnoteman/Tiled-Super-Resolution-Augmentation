# Tile-level error detection for game-frame super-resolution

Open `experiment.ipynb` and start at **Results reader: setup** to reproduce the figures from the saved artifacts without training or CUDA. Run commands from the repository root.

#### Reproducing the artifacts

Phase 3 reads these files. If a **required** file is missing, the cell stops and prints the command that regenerates it. If an **optional** file is missing, its panels are skipped with a message.

**Where the detector numbers come from.** The setup cell picks the detector results directory `DET`:

| `DETECTOR_SET` | `DET` | methods shown |
|---|---|---|
| `"default"` (the study) | `results/compact_rgb_sobel/` if its `summary_x2.json` exists (a new default run of the script) | Sobel, compact RGB |
| `"default"`, before any new run | `results/compact_disc/` (historical archive), **filtered** to Sobel + compact RGB | Sobel, compact RGB |
| `"historical"` (appendix only) | `results/compact_disc/` | all five original methods |

The setup cell prints which source is in use. In the filtered fallback every number shown is the archived value for that method: AP, AUROC, per-frame top-60 error, per-method bootstrap CIs and the compact RGB − Sobel paired difference do not depend on which other methods were in the run (the bootstrap resamples are drawn independently of the method set). Only the latency rows carry that context, because they were timed interleaved with all five methods. The saved figures in this notebook were made with `DETECTOR_SET = "default"`.

**The historical archive is never overwritten.** `results/compact_disc/` and `checkpoints/compact_disc/` hold the original five-method run (log: `results/compact_disc/run_x2.log`). The script refuses `--out-tag compact_disc`, so new runs go to their own directories.

| file(s) | needed for | produced by |
|---|---|---|
| `results/bicubic_x2_test.csv`, `results/espcn_color_x2_test.csv` | SR comparison (required) | Phase 2 of this notebook |
| `<DET>/summary_x2.json`, `bootstrap_x2_test.json`, `perframe_<method>.csv`, `latency_x2.csv` | detector metrics, CIs, latency (required) | `compact_disc_experiment.py` |
| `<DET>/test_scores_x2.npz` | ROC/PR, per-game CIs, tile maps (optional) | `compact_disc_experiment.py` |
| `<DET>/latency_raw_x2.npz` | latency distribution panel (optional) | `compact_disc_experiment.py` |

**Step 1: dataset and SR (this notebook).** Run Phase 1 and Phase 2 from the top. This downloads the dataset (kagglehub), writes `data/processed/`, loads the residual ESPCN checkpoint, and writes the two SR CSVs. If weights are missing or need regenerating, set `RETRAIN_ESPCN = True` in the ESPCN cell (about 20 min on an RTX 4070).

**Step 2: tile labels.** The default benchmark computes missing labels from the residual ESPCN checkpoint and caches them locally. No historical notebook or large detector checkpoint is needed for the default study. For the optional full benchmark, the original label and large-detector training cells are in Git history:

```
git show dc03724:experiment.ipynb > experiment_dc03724.ipynb
```

In that copy, run Phases 1-3 up to and including *Compare on the test split: discriminators vs Sobel*. Its Phase 2 retrains the ESPCN. It writes the labels `checkpoints/tile_err_espcn_color_x2_blocks_{train,val,test}.pt` and `results/tiledetect_espcn_color_x2_blocks.csv` (the script checks Sobel against it). The same run also writes the large checkpoints `checkpoints/disc_color_espcn_color_x2.pt` and `checkpoints/disc_espcn_color_x2.pt`; only the optional full benchmark needs them. Its Phase 4 (non-interleaved latency) is superseded and not needed.

**Step 3: detectors, evaluation, bootstrap and latency.** Run from the project root. The latency stage needs CUDA. The default benchmark evaluates **Sobel and compact RGB only** (Sobel is not trained). It needs no large checkpoint and never trains, tests, times or compares a large or G-buffer model. It writes to `results/compact_rgb_sobel/` and `checkpoints/compact_rgb_sobel/`, which this reader then uses in place of the archive.

```
python compact_disc_experiment.py --selftest                 # shapes, input checks, top-60 metric, method sets; writes nothing
python compact_disc_experiment.py                            # default: train compact RGB + eval + latency
python compact_disc_experiment.py --stages eval latency      # reuse checkpoints/compact_rgb_sobel/
python compact_disc_experiment.py --stages eval latency --compact-ckpt-dir checkpoints/compact_disc
                                                             # re-evaluate the archived compact RGB weights (read-only), no training
```

Optional, historical: `python compact_disc_experiment.py --benchmark full` reruns the original five-method benchmark (needs the large checkpoints from step 2). It writes to `results/compact_disc_full/` and `checkpoints/compact_disc_full/`, not to the archive.

The script records the label source and verification results in `label_check.json`. It compares results with the historical `tiledetect_espcn_color_x2_blocks.csv` in `reuse_check.json`; fresh labels from a different ESPCN checkpoint need not reproduce the old Sobel scores. If ESPCN is retrained, rerun the detector benchmark so its labels and results match the new checkpoint. A new latency run will produce new timings.

Other files in `results/` come from earlier exploratory runs and are not used below.

#### Appendix (optional, historical): large and G-buffer detectors

The large RGB discriminator (`TileDiscriminator`, width 45, 275,041 parameters), the compact RGB+G-buffer model (7,609) and the large dual RGB+G-buffer model (`DualTileDiscriminator`, 278,721) were removed from the default study. Their results are not deleted:

- **Saved original artifacts:** `results/compact_disc/` (all five methods: `summary_x2.json`, `bootstrap_x2_test.json`, `perframe_<method>.csv`, `test_scores_x2.npz`, `latency_x2.csv`, `latency_raw_x2.npz`, run log `run_x2.log`) and `checkpoints/compact_disc/` (compact RGB and compact RGB+G-buffer weights). The large weights stay at `checkpoints/disc_color_espcn_color_x2.pt` and `checkpoints/disc_espcn_color_x2.pt`. The script never writes to these paths.
- **View them:** set `DETECTOR_SET = "historical"` in *Results reader: setup* and rerun the Phase 3 code cells. Every table and figure then shows all five methods from the archive, with the G-buffer variants as ablations below a dotted line. With `SAVE_FIGS = True` those figures go to `results/figures/historical/`, so the default figures are not overwritten. The summary above describes the default set only.
- **Rerun them:** `python compact_disc_experiment.py --benchmark full` (needs the large checkpoints) writes a fresh five-method run to `results/compact_disc_full/`. To view that run, point `ARCHIVE_DET` at it.

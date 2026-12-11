# F1 onboard clip localization

Code for a Kaggle competition on locating short onboard clips from the 2025 Formula 1 season on their circuit. The final submission scored 0.92512 on the public leaderboard.

## The task

A clip is 5 to 15 seconds of one car's onboard camera: 1920x1080, 50 fps, with sound. For every validation clip the submission gives:

1. the circuit (exact match, 10% of the clip score),
2. the lap position at the first and the last frame, as a fraction of the lap from 0 to 1 (40%),
3. six path points at 25, 35, 45, 55, 65 and 75% of the clip's duration (50%). They are compared with the true path after a free rotation, scale and translation.

A wrong circuit scores zero for the clip. The leaderboard is the mean over circuits of the mean clip score, so every circuit counts the same.

The data has 15,240 training clips from 20 circuits with 50 Hz telemetry (position, speed, heading, lap fraction), 10,440 validation clips from 23 circuits, and a 1,001-point map of the racing line for each of 24 circuits. Three validation circuits (Miami, Sao Paulo, Dutch) have no training clips at all. External data was not allowed. Pretrained models were.

## Method

### Circuit labels

Frames are described with a frozen DINOv2 ViT-S on the band of the image above the car. Each validation clip gets the circuit that its nearest training frames vote for. Clips of the three circuits without training clips match other validation clips much better than any training clip. They are clustered, a person names the clusters from montage images, and a second vote spreads those names. The labels are then checked three times: against per-circuit position classifiers, against the image model below used as a circuit classifier, and (for the three new circuits) against how well the clip's turns fit each map.

### Speed and turning

A small CNN reads optical flow between consecutive frames and predicts speed and yaw rate. A second CNN predicts speed from the spectrogram of the engine sound. Sound speed carries over to new circuits much better than flow speed (about 2% error on the distance of a clip against 5 to 7%).

### Position on the 20 circuits with training clips

A DINOv2 ViT-B is fine-tuned on training frames to classify the circuit and the 5 m bin of the lap. For a clip, the per-frame log-probabilities are decoded into one trajectory: a start position and a speed scale on top of the flow distance, a correction from the circuit's usual speed profile, then forward-backward smoothing. The path points are the map at the decoded positions.

### Clips that share frames

Many clips are overlapping windows of the same lap videos. A validation clip that shares frames with a training clip takes that clip's telemetry directly. This touched 15% of the validation clips on those circuits.

### Position on the three circuits without training clips

The clip's heading profile (yaw from flow, speed from sound) is matched against the map. Those placements then train a position classifier on the clips themselves, cross-fitted over five folds: one round with an MLP on the frozen embeddings, one round with a fine-tuned ViT-S. The second round removes most of the gross errors.

### Miami shift

Miami clips are moved forward by 0.3 s of their own speed. This value was picked from public leaderboard scores, with no held-out data behind it. Without it the same file scored 0.92324.

## How to run

The original run was on Linux. The scripts use forked worker processes, so use Linux. You also need Python 3.11 and a GPU for the two image models.

```sh
uv sync                      # or: pip install av huggingface-hub numpy opencv-python pandas pyarrow timm torch jupyter
uv run jupyter lab notebooks/pipeline.ipynb
```

Set these before starting Jupyter, or edit the first cell of the notebook:

| Variable | Meaning |
|---|---|
| `F1SLAM_ROOT` | working folder on a big disk; extracted features, models and CSVs are written under it |
| `F1SLAM_DATA` | folder with `train.csv`, `train_telemetry.csv`, `sample_submission.csv` and `tracks/` (default `<root>/data/raw`) |
| `F1SLAM_TARS` | folder with `train.tar` and `validation.tar` (default `<root>/tars`) |
| `F1SLAM_HF_DATASET` | Hugging Face dataset id of the competition data, used only by the download cell |
| `KAGGLE_COMPETITION` | competition slug, used only by the optional submit cell |
| `F1SLAM_PROCS` | worker processes and CPU threads (default: all cores) |

The notebook runs top to bottom and writes `submissions/submission.csv`. Each stage has a switch in the first cell, and each stage writes its results to disk, so a run can be stopped and continued.

Stage 2 stops for a person. It writes montage images of clusters of validation clips, and you fill in which clusters show Miami, Sao Paulo and the Dutch circuit. The cells hold the cluster numbers of the original run, but the numbering can change on a rerun, so check them against the images.

## What the notebook reproduces

It runs the same code with the same settings as the run that produced the submitted file. It will not produce the same file, and I have not rerun it from raw data to see what it scores. The reasons:

- Training is not deterministic, and five models are trained (two flow models, the sound model, two image models), plus five folds of self-training.
- The first labels of the three new circuits depend on clusters picked by eye.
- The submitted file was built up over about nine days. Earlier position methods were replaced one by one, and only their circuit labels survive in the final file. The notebook keeps the steps that feed the final file and leaves the replaced ones out.
- Several steps of the original run were one-off snippets that were never saved as scripts. They are scripts here (`relabel2.py`, `circuit_relabel.py`, `mapfit.py`, `end_shift.py`, and the `--labels-out` and `--add` options of `unseen_relabel.py` and `pos2sub.py`), rebuilt from the logs of the original run.

What was checked:

- The last three steps (`predict_overlap.py`, `end_shift.py`, `pos2sub.py` with the Miami shift) were run with this code on the saved intermediate files of the original run. Each gives a file identical to the original, byte for byte, including the submitted one.
- Every other step was run on a sample of 23 training and 14 validation clips with tiny training settings, to confirm that the code runs and the files connect. That says nothing about scores. `val_frame_stats.py`, `unseen_cluster.py`, `unseen_vote.py` and `merge_unseen.py` need more clips than the sample has and were only read and linted.

So 0.92512 is the score of the original run. A fresh run should land near it only if the seed clusters are chosen as carefully and training goes as well.

## Cost

The original run used CPU machines with 24 cores and about 20 GB of memory, and one A100 (40 GB) for the image models. Times below are from that run where they were written down.

| Stage | Hardware | Time |
|---|---|---|
| Stored frames (25,680 clips) | CPU, 22 processes | not recorded, several hours |
| Optical flow | CPU | about 40 min on 7 machines (about 5 machine-hours) |
| Per-frame scenery pictures | CPU | about 15 min on 9 machines (about 2 machine-hours) |
| Sound spectrograms | CPU | not recorded |
| Frame embeddings, two sets | CPU or GPU | not recorded (CPU, 10 parallel shards) |
| Flow model `f50b`, 30 epochs | CPU | not recorded |
| Flow model `f50gc`, 30 epochs | GPU | about 4.5 h (9 min per epoch, limited by batching on the CPU) |
| Sound model `aud_fc` | CPU | about 2.5 h |
| MLP position classifiers, 20 circuits | CPU | about 10 min on 4 machines |
| Image model, ViT-S, 3 epochs | GPU | about 45 min |
| Image model, ViT-B, 3 epochs | GPU | about 50 min |
| Self-training, 5 folds of ViT-S | GPU | about 8 min per fold |
| The same 5 folds on CPU | CPU | more than 7 h per fold (this is how the submitted file was made, with batch size 128) |
| Map matching, decoding, overlap search | CPU | not recorded; each ran inside a 3 h limit on one machine |

In total about 7 GPU hours on an A100 if the self-training folds run on the GPU, plus CPU time that was not fully recorded. Disk: about 270 GB for the two tars and about 130 GB for extracted features (stored frames about 66 GB, flow about 37 GB, the rest smaller; these are estimates from per-clip sizes).

## Layout

```
notebooks/pipeline.ipynb     the whole pipeline, stage by stage
src/f1slam/                  library code
  data.py                    paths and loaders
  embed.py                   frozen DINOv2 frame descriptors
  retrieval.py, align.py     nearest-neighbour circuit vote and clip alignment (first labels)
  flownet.py                 speed and yaw rate from optical flow
  audnet.py                  speed from engine sound
  dr.py, fuse.py             dead reckoning and map matching
  posclf.py                  MLP position classifier and the trajectory decoders
  posnet.py                  fine-tuned image position model
  metric.py, submission.py   competition metric and CSV checks
scripts/                     one file per pipeline step, called by the notebook
tests/                       unit tests of the metric
```

Data, extracted features, model weights and CSV files are not in the repository.

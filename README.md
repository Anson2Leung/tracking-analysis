# tracking-analysis

Compares detectors as the front end of a multi-object tracking pipeline for underwater fish video:
train or load a detector, write detections, track them (IoU, ByteTrack, OC-SORT, BoT-SORT or your
own tracker), and score the tracks (HOTA, MOTA, IDF1) against a frozen baseline. Every comparison
also runs the trackers on ground-truth boxes (the `oracle`) to show what is lost to detection.

Started as a copy of the CDC 2026 Fish Challenge team code (uh-cdc-challenge/CDC-Challenge-2026,
branch `track/base-model`); the package was renamed from `cdc` to `trackan`.

## Findings

The results in the order we found them. IDF1 is pooled over the FishTrack23 `holdout` recordings
unless stated. Tables and commands are in the [tracking guide](src/trackan/track/README.md).

1. **Tuned baselines.** YOLOX-S and RF-DETR Small trained on FishTrack23, tracked with BoT-SORT,
   score IDF1 55.5 and 56.9. Baselines v1 (FishTrack23 and competition,
   [table](baselines/v1/BASELINE.md)) and v2 (larger detectors, [table](baselines/v2/BASELINE.md))
   are frozen. Our scorers equal the team's `doc04.py` on every chunk.
2. **The oracle.** BoT-SORT on ground-truth boxes scores IDF1 99.9, against about 60 on detections,
   so detection, not tracking, is the limit. Wrong identity is only 4% of lost matches
   ([table](src/trackan/track/README.md#where-identities-are-lost)).
3. **Why detection fails.** Small fish: RF-DETR Small finds 37% of fish under 32x32 px against
   85-90% of larger ones (tune half). Many boxes counted as false match unlabeled fish, and
   interpolated labels are found about as often as hand labels
   ([details](src/trackan/track/README.md#why-the-detectors-miss-fish)).
4. **The team's models.** RF-DETR-L (base and comp) and YOLO26-X, run as the team runs them, reproduce
   the team's detection F1 on held-out chunks 0306 and 0507 (0.960 against 0.961), and tiling is not
   the cause of the RF-DETR-L gap ([commands](src/trackan/track/README.md#running-the-teams-models-and-tracker-as-the-team-does)).
   Trackers differ by a few points; the detector decides the score.
5. **Pretrained re-ID.** A person re-ID model (OSNet x0.25) and animal re-ID models (MegaDescriptor-T/L)
   inside BoT-SORT made it worse. Lower appearance cutoffs did not help; cutoff 0 nearly removes
   the loss, so appearance matching, not the integration, is the cause.
6. **Fish-tuned re-ID.** We cut 47,673 training crops of 6,696 fish tracks from the FishTrack23
   training splits and fine-tuned OSNet and MegaDescriptor-T. Matching improved (mAP 88.6 to 95.2 and
   84.3 to 94.0), but tracking gained only 0.3-0.4 IDF1 over the pretrained model and stayed about 4
   below motion only.
7. **Re-ID on the team's detectors** ([table](src/trackan/track/README.md#re-id)):

   | Detector | BoT-SORT, motion only | With re-ID (five models) | Oracle |
   |---|---|---|---|
   | RF-DETR-L base | 58.40 | 55.5 to 55.8 | 99.99 |
   | RF-DETR-L comp | 59.73 | 51.8 to 52.1 | 99.99 |
   | YOLO26-X | 21.79 | 21.1 to 21.3 (no clear difference) | 99.99 |
   | RF-DETR Small / YOLOX-S (ours) | 56.9 / 55.5 | 52.0 / 51.9 and 52.9 / 53.0 (MegaDescriptor) | 99.9 |

   Rule: adopt a model only if holdout IDF1 beats motion-only BoT-SORT with the 95% interval of
   the difference above zero. None did, so **re-ID is not adopted**. On the two team chunks every
   model changes the score by at most 0.4.

Two copies of the competition data exist (old and new release); see
[The Competition_Dataset](src/trackan/track/README.md#the-competition_dataset). Weight and data
paths on Koa: [Where things are on Koa](src/trackan/track/README.md#where-things-are-on-koa).

## Setup

Install uv (https://docs.astral.sh/uv/), then from the repo root:

    uv sync                    # light install: data, tracking, scoring, tests
    uv sync --extra detect     # GPU machines: adds torch, rfdetr

Python 3.11 is pinned in .python-version, and uv.lock pins every package. Without uv, use
`pip install -r requirements.txt` (light) or `requirements-detect.txt` (adds torch and rfdetr);
both are exported from uv.lock (`uv export --no-hashes --no-emit-project [--extra detect]`).

## Training and validation data

**Our detectors.** YOLOX-S and RF-DETR Small were trained by us on the FishTrack23 `train` splits
(shards 1-4: 376,996 frames and 754,883 boxes, one `fish` class; about 81% of the boxes are interpolated
between labeled frames). Shard 4 alone holds 22,936 of those frames and 33,269 boxes, so shards 1-3 hold
the rest. The recordings of shard 1 are named CDFW-LakeCam and those of shards 2-4 SEFSC-SeaMap. The
FishTrack23 `validate` split (shard 4 only) is their validation set, and it also picks the YOLOX
best checkpoint. FishTrack23 has no test split, so the same `validate` split is what we score on,
cut by recording as below.

**The team's detectors.** RF-DETR-L (base and comp) and YOLO26-X were tuned by Michael and Jalen. We
did not train them; we only run them and score their detections.

**Scoring sets.** The tracking results use these sets (frozen in `baselines/`):

| Set | Source | Role | Size |
|---|---|---|---|
| `ft23-validate`, `tune` half | FishTrack23 `validate` | choose tracker settings | 18 recordings, 249 chunks |
| `ft23-validate`, `holdout` half | FishTrack23 `validate` | verdict; read sparingly | 17 recordings, 160 chunks |
| `comp-validate` | competition `validate` | report | labeled chunks only |
| `comp-extra` | competition supplement | check on competition footage | too few recordings for a verdict |

The halves are cut by recording (a hash of the recording id), so no recording is in both. Never
train or tune on the `holdout` recordings. The two competition releases are described in
[The Competition_Dataset](src/trackan/track/README.md#the-competition_dataset).

**Re-ID models.** The fish-tuned OSNet and MegaDescriptor-T were fine-tuned on crops from the
FishTrack23 `train` splits only (47,673 crops, 6,696 fish tracks; every 10th frame, at most 16 crops per track, boxes of at least 16
pixels), never from recordings that also appear in the validate split.

## Data

The official data is never committed. Keep the download outside the repo, or in the top-level
data/ folder, which git ignores:

    data/<wave>/participants/manifest.json
    data/<wave>/participants/train/<chunk>/images/*.jpg
    data/<wave>/participants/train/<chunk>/annotations.json

The format is described in the organizers' helper repo:
https://github.com/Lukas-Moroz/fish-tracking-coco-tools (docs/DATA_FORMAT.md).

FishTrack23 (the Girder downloader requires an explicit destination):

    uv run --with girder-client python scripts/downloadfishtrack.py --out /scratch/user/fishtrack23
    sbatch scripts/download_viame.slurm /scratch/user/fishtrack23

The preprocessed release (zipped shards on Google Drive) is unzipped with
`scripts/unzip_fishtrack23.py` and converted for YOLOX training as described in
[the baseline guide](src/trackan/track/baseline/README.md#route-2-preprocessed-release-from-google-drive).

For development and tests, build the public synthetic example (writes data/demo_001/participants):

    scripts/build_synthetic.sh

Converters (all take a release root; `--splits`, `--waves`, `--exclude` and `--overwrite` work on
the YOLO and COCO ones):

    uv run python -m trackan.data.yolo data/<wave>/participants --out data/yolo     # Ultralytics dataset
    uv run python -m trackan.data.coco data/<wave>/participants --out data/coco     # COCO JSON; add --rfdetr for RF-DETR layout
    uv run python -m trackan.data.mot data/<wave>/participants --out data/mot       # MOTChallenge ground truth for TrackEval
    uv run python -m trackan.data.stats data/<wave>/participants                    # numbers describing the data

`yolo` symlinks images (`--copy` copies them). `coco` image ids are the 8-digit VVCCSFFF filename as
an integer. `mot` writes `data/mot/gt/mot_challenge/CDC-<split>/<chunk>/`. `stats` writes
`runs/stats/report.md` and histograms; runs/ is git-ignored and the PNGs come from official boxes, so
keep them local and share only the aggregate tables. How TrackEval reads the MOT files and the
loader-to-tracker sanity test are in the
[tracking guide](src/trackan/track/README.md#how-trackeval-reads-the-mot-files).

## Run

- Track, score and compare: the [tracking guide](src/trackan/track/README.md), including the
  one-script Koa test (`sbatch src/trackan/track/run_tracking_test.slurm DIR`),
  [tracking from det files](src/trackan/track/README.md#track-from-detections-any-tracker),
  [scoring](src/trackan/track/README.md#evaluate-tracking),
  [comparing with the frozen baseline](src/trackan/track/README.md#compare-with-the-frozen-baseline)
  and [re-ID](src/trackan/track/README.md#re-id).
- Train detectors (YOLOX, RF-DETR) and write det files: the
  [baseline guide](src/trackan/track/baseline/README.md).
- Old and new names of renamed files:
  [Renamed files and commands](src/trackan/track/README.md#renamed-files-and-commands).

## Tests and lint

    uv run pytest
    uv run ruff check .
    uv run ruff format .

CI runs all three on every push to main and on every pull request.

## Layout

    src/trackan/data       loading the data, format converters (COCO, YOLO, MOT)
    src/trackan/track      trackers, detector backends, det-file runner, Koa test scripts
    src/trackan/track/baseline  detector training (YOLOX, RF-DETR) and data prep
    src/trackan/score      metrics (TrackEval), frozen baseline, comparison, error analysis
    baselines/             baseline settings and frozen tables
    tests/                 pytest tests, run on the synthetic example
    scripts/               data download, unzip helpers and Koa jobs

## Third-party models

OSNet x0.25 is by Kaiyang Zhou, Yongxin Yang, Andrea Cavallaro and Tao Xiang
([deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid)). "x0.25" is the width
multiplier: each layer has a quarter of the channels of the full OSNet (x1.0). We start from the
weights trained on MSMT17, a set of photos of people. The authors list them in their
[model zoo](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO) (same-domain table, row
`osnet_x0_25`, column `msmt17`). We took the download link from
[BoxMOT's model catalog](https://github.com/mikel-brostrom/boxmot/blob/master/boxmot/reid/core/catalog.py),
which points to the same Google Drive file. The weights are not redistributed here.

> K. Zhou, Y. Yang, A. Cavallaro, T. Xiang. Omni-scale feature learning for person
> re-identification. ICCV 2019.

MegaDescriptor ([L-224](https://huggingface.co/BVRA/MegaDescriptor-L-224),
[T-224](https://huggingface.co/BVRA/MegaDescriptor-T-224)) is by Vojtěch Čermák, Lukáš Picek,
Lukáš Adam and Kostas Papafitsoros, licensed
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial, with attribution).
Its backbone is the Swin Transformer (Liu et al., ICCV 2021). The weights are downloaded by the user
and are not redistributed here. Weights fine-tuned from them stay under CC BY-NC 4.0 and are never
committed.

> V. Čermák, L. Picek, L. Adam, K. Papafitsoros. WildlifeDatasets: An open-source toolkit for animal
> re-identification. WACV 2024, pp. 5953-5963.

# tracking-analysis

Compares detectors (YOLOX-S, RF-DETR Small) as the front end of a multi-object
tracking pipeline for underwater fish video: train each detector on FishTrack23,
write detections, track them (IoU, ByteTrack, OC-SORT, BoT-SORT or your own tracker),
and score the tracks (HOTA, MOTA, IDF1) against a frozen baseline.

Started as a copy of the CDC 2026 Fish Challenge team code
(uh-cdc-challenge/CDC-Challenge-2026, branch `track/base-model`); the package was
renamed from `cdc` to `trackan`.

## Status (2026-12-14)

- Baselines v1 (FishTrack23 and competition, [table](baselines/v1/BASELINE.md)) and v2 (larger
  detectors, FishTrack23 only, [table](baselines/v2/BASELINE.md)) are frozen. To beat: BoT-SORT,
  FishTrack23 holdout pooled IDF1 56.9 (RF-DETR Small) and 55.5 (YOLOX-S).
- Our scorers equal the team's `doc04.py` on every chunk of v1 and v2 (`scripts/crosscheck_doc04.slurm`
  ran on all three splits; the stored scores did not change).
- Detection, not tracking, is the limit: BoT-SORT scores IDF1 99.9 on ground-truth boxes against about
  60 on detections, and "wrong identity" is only 4% of lost matches. A person re-ID model in BoT-SORT
  made it worse. That 4% is under the 33% we had set for training a fish re-ID model; we now plan to
  train one anyway, as an experiment (below).
- The team's setup (RF-DETR-L at 864 px, YOLO26-X, their ByteTrack) is rebuilt as a separate
  pipeline, and six stages of it are identical to the team's code (`trackan.score.compare_team`).
- Detection diagnosis (`scripts/diagnose.slurm`, baseline v1): small fish are the main loss
  (RF-DETR Small finds 37% of fish under 32x32 px against 85-90% of larger ones on the FishTrack23
  tune half), 27% of boxes at confidence 0.5 or more match no label (crops show many are unlabeled
  fish), and interpolated labels are found almost as often as hand labels (68.7% against 71.9%).
  On competition extra the best boxes are 1.2-1.3 times the label size.
- **Two copies of the competition data.** The old copy (`Competition_Dataset_old`) has image files for
  about half of the frames (796 train, 170 validate, 547 extra); chunk 0306 had no labels and 15 of 31
  images, 0507 had 20 of 40. The new copy (release wave_003_cropped_r1, in
  `/home/ansonl32/koa_scratch/CDC`, linked as `Competition_Dataset`) has every train and validate image,
  and 0306 and 0507 are labeled and complete (1,936 jpgs under train and validate against 1,927
  manifest frames; the 9 extra are unexplained). The v1 competition rows were redone on the new copy
  (`$SCRATCH/runs/baseline-v1-newdata`): detection score RF-DETR/YOLOX 0.203/0.078 on validate and
  0.220/0.136 on extra, BoT-SORT IDF1 48.6/22.3 and 48.5/29.7, oracle 96.3-99.8, and our scorers agree
  with the team's on every chunk. [`baselines/v1`](baselines/v1/BASELINE.md) holds both sets of tables.
- Held-out chunks 0306 and 0507 (`scripts/reproduce_team.slurm`, baseline v3, commit 444f36e): YOLO26-X
  with the team's ByteTrack gives detection F1 0.960 (mean of 3 seeds) against the team's published
  0.961. Seed 0 scores IDF1 95.1-98.6 across five trackers (oracle 99.4-100); the RF-DETR-L
  `base_last`/`comp_last` files score 63-72. Cutting frames into 704 px tiles is not the cause
  (`scripts/tile_test.slurm`, six other validate chunks: detection score 0.338 tiled against 0.158 whole
  for `base_last`, 0.257 against 0.132 for `comp_last`).
- Errors of the larger detectors (`scripts/error_analysis.slurm`, `scripts/diagnose.slurm`, baseline
  v2, tune half): wrong identity is still 4% of lost matches. RF-DETR-L matches 34% of fish under
  32x32 px against 22% for RF-DETR Small; larger fish change little
  ([table](src/trackan/track/README.md#where-identities-are-lost)).
- **Fish re-ID** (in progress; code on branch `reid-fish`; commands under
  [Re-ID](src/trackan/track/README.md#re-id)). Models and credits: [Third-party models](#third-party-models).
  1. Done: pretrained MegaDescriptor-L-224 and -T-224 (animal re-ID) made BoT-SORT worse. Held-out
     IDF1 is 52.0 and 51.9 with RF-DETR Small and 52.9 and 53.0 with YOLOX-S, against 56.9 and 55.5
     without re-ID.
  2. Done: 47,673 training crops of 6,696 fish tracks, cut from the FishTrack23 training splits only.
  3. Done: lower appearance cutoffs (0.4, 0.25, 0.1; default 0.62) with pretrained
     MegaDescriptor-T do not help. Tune-half IDF1 averaged over the two detectors is 55.5 to 55.8,
     against 60.3 without re-ID (oracle 99.9). `holdout` was not read.
  4. Done: fine-tuning on the crops improved fish matching on set-aside training recordings. mAP went
     from 88.6 to 95.2 (OSNet x0.25) and from 84.3 to 94.0 (MegaDescriptor-T).
  5. Done: cutoff 0 with MegaDescriptor-T gives tune IDF1 59.2 averaged (60.3 without re-ID), so
     appearance matching, not the integration, causes nearly all of the loss. Tracking with the
     fine-tuned models at the default cutoff: 56.2 (OSNet x0.25) and 56.1 (MegaDescriptor-T), only
     0.3 to 0.4 above the pretrained MegaDescriptor-T (55.8) and still 4 below motion only.
  6. Done: cutoffs 0.4, 0.25 and 0.1 with the fine-tuned OSNet give tune IDF1 56.2, 56.1 and 55.8,
     so the cutoff makes no useful difference.
  7. Done: the five re-ID models on the team's detectors, FishTrack23 `holdout`, against motion-only
     BoT-SORT (58.4 RF-DETR-L base, 59.7 RF-DETR-L comp, 21.8 YOLO26-X; oracle 99.99). Every model
     is worse on both RF-DETR-L detectors with the 95% interval below zero (base 55.5 to 55.8, comp
     51.8 to 52.1) and no clear difference on YOLO26-X (21.1 to 21.3). Re-ID is not adopted. The team
     chunks (two) change by at most 0.4. MegaDescriptor-L on FishTrack23 timed out and is being rerun
     with a longer limit ([table](src/trackan/track/README.md#re-id)).
  - Next steps:
    1. Add MegaDescriptor-L on FishTrack23 when its rerun finishes.
    2. Try OSNet x1.0 only if fine-tuned x0.25 clearly beats the pretrained x0.25 in tracking (it
       did not).
  - Rule: adopt a model only if FishTrack23 holdout IDF1 beats motion-only BoT-SORT with the 95%
    interval of the difference above zero. None did.
- Every new freeze and comparison includes `oracle` rows (trackers on ground-truth boxes).
- Weight and data paths: [Where things are on Koa](src/trackan/track/README.md#where-things-are-on-koa).

## Setup

Install uv (https://docs.astral.sh/uv/), then from the repo root:

    uv sync                    # light install: data, tracking, scoring, tests
    uv sync --extra detect     # GPU machines: adds torch, rfdetr

Python 3.11 is pinned in .python-version, and uv.lock pins every package. Without uv, use
`pip install -r requirements.txt` (light) or `requirements-detect.txt` (adds torch and rfdetr);
both are exported from uv.lock (`uv export --no-hashes --no-emit-project [--extra detect]`).

## Data

The official data is never committed. Keep the download outside the repo,
or in the top-level data/ folder, which git ignores:

    data/<wave>/participants/manifest.json
    data/<wave>/participants/train/<chunk>/images/*.jpg
    data/<wave>/participants/train/<chunk>/annotations.json

The format is described in the organizers' helper repo:
https://github.com/Lukas-Moroz/fish-tracking-coco-tools (docs/DATA_FORMAT.md).

The FishTrack23 Girder downloader also requires an explicit destination:

    uv run --with girder-client python scripts/downloadfishtrack.py --out /scratch/user/fishtrack23
    sbatch scripts/download_viame.slurm /scratch/user/fishtrack23

The preprocessed FishTrack23 release (zipped shards on Google Drive) is unzipped with
`scripts/unzip_fishtrack23.py` and converted for YOLOX training as described in
[the baseline guide](src/trackan/track/baseline/README.md#route-2-preprocessed-release-from-google-drive).

### Community Fish Detection Dataset (LILA)

The LILA Community Fish Detection Dataset is separate from the competition
release above. Download its metadata and images to a local folder (the full
image collection is very large; `--prefix` can restrict the S3 image key
prefix, and `--metadata-only` skips images):

    uv run python scripts/download_community_fish.py --out /scratch/user/community-fish --metadata-only
    uv run python scripts/download_community_fish.py --out /scratch/user/community-fish
    uv run python scripts/download_community_fish.py --out /scratch/user/community-fish --2prefix marine_detect

Image downloading uses the AWS CLI to sync the public LILA S3 bucket and can
resume an interrupted download. The metadata ZIP is downloaded separately.
The scripts do not download images unless requested by running without
`--metadata-only`.

On a SLURM cluster with `uv` and the AWS CLI available, pass the destination
as the first job argument. The job uses `aws` if it is already on `PATH`, and
otherwise tries `module load awscli`. Module names vary by cluster; if that
name is unavailable, use `module spider awscli` to find the cluster's AWS CLI
module and load it before submitting:

    module load tools/awscli/2.17.54-GCCcore-13.2.0
    sbatch scripts/download_community_fish.slurm /scratch/$USER/community-fish

Additional downloader options can follow the destination, such as `--prefix
marine_detect`. The job writes `download_lila_<job-id>.log` and `.err` in the
submit directory.

Convert the downloaded metadata and images into a detector-ready COCO or
Ultralytics YOLO directory. Conversion always selects a single `fish` class.
COCO JSON files are written per split, and image files are symlinked unless
`--copy-images` is specified:

    uv run python -m trackan.data.community_fish data/community-fish/community_fish_detector_20261029.json.zip --images data/community-fish/images --out data/community-fish-coco --format coco
    uv run python -m trackan.data.community_fish data/community-fish/community_fish_detector_20261029.json.zip --images data/community-fish/images --out data/community-fish-yolo --format yolo

If the metadata archive contains multiple JSON files, pass the desired archive
path with `--member`. Converted images use the split in their COCO `split`
field, a split directory, or filename suffix (`train`, `val`/`valid`, or
`test`), in that order; filenames without a split marker go into `train`. Use
`--overwrite` only when replacing a generated output directory. Source and
output image directories must not overlap. The original LILA files and
category names are described at
https://lila.science/datasets/community-fish-detection-dataset/.

For development and tests, build the public synthetic example:

    scripts/build_synthetic.sh   # writes data/demo_001/participants

Convert the train and validate chunks to an Ultralytics YOLO dataset
(images are symlinked, labels written, plus data/yolo/dataset.yaml):

    uv run python -m trackan.data.yolo data/<wave>/participants --out data/yolo

Pass several release roots to merge waves. Options: --splits, --waves,
--exclude (chunk, recording or video ids to hold out), --copy to copy
images instead of symlinking, --overwrite to replace an existing dataset.
Then train with, for example, yolo detect train data=data/yolo/dataset.yaml.

Convert to COCO detection JSON, one file per split (data/coco/train.json,
data/coco/validate.json), used as ground truth for mAP scoring:

    uv run python -m trackan.data.coco data/<wave>/participants --out data/coco

Image ids are the 8-digit VVCCSFFF filename as an integer, so they are the
same on every run. Images carry chunk_id and frame, annotations carry
track_id. Add --rfdetr to write the layout RF-DETR trains from instead
(train/ and valid/ folders, each with _annotations.coco.json and symlinked
images), then train with RFDETRNano().train(dataset_dir="data/coco").
--splits, --waves, --exclude and --overwrite work as for YOLO.

Convert every chunk to MOTChallenge ground truth for TrackEval, one
sequence per chunk:

    uv run python -m trackan.data.mot data/<wave>/participants --out data/mot

This writes data/mot/gt/mot_challenge/CDC-<split>/<chunk>/ with
seqinfo.ini, gt/gt.txt and gt/id_map.json (MOT id to official track_id;
ids are 1..n per chunk in track_id order), plus seqmaps/CDC-<split>.txt.
trackan.data.mot.write_tracker writes tracker output in the matching format
(frame, id, left, top, width, height, conf, -1, -1, -1).

What TrackEval (trackeval/datasets/mot_challenge_2d_box.py, commit 12c8791)
does with these files, and the settings that follow:

- Column 7 of gt is a flag and rows with 0 are dropped, column 8 is the
  class and only class 1 (pedestrian) is scored. We write 1, 1, 1, so fish
  are scored as pedestrian. Use CLASSES_TO_EVAL ["pedestrian"].
- The frame column must be a whole number from 1 to seqLength, and
  seqLength is read from seqinfo.ini.
- Use GT_FOLDER data/mot/gt/mot_challenge, BENCHMARK "CDC" and
  SPLIT_TO_EVAL "train" or "validate". Tracker files go in
  TRACKERS_FOLDER/CDC-<split>/<tracker>/data/<chunk>.txt.
- TrackEval still uses np.float, np.int and np.bool, which numpy 2
  removed. Set them to float, int and bool before importing it
  (see tests/test_mot.py).

### Validate the loader-to-tracker pipeline

`tests/test_bytetrack_oracle.py` feeds each chunk's per-frame boxes from
`load_release` to ByteTrack in the order the loader returns them, assigning a
confidence of 1.0 because ground-truth boxes stand in for detections. It checks
that every frame retains one tracker ID per official fish, maps those IDs back
through `id_map.json`, writes output with `write_tracker`, and evaluates it
with TrackEval. The expected result is near-perfect HOTA, CLEAR MOTA, and IDF1;
this is a pipeline sanity check, not a tracking result.

Install the project dev dependencies and the official ByteTrack checkout in the
same environment, then run the synthetic example:

    scripts/build_synthetic.sh
    uv run pytest tests/test_bytetrack_oracle.py -q

The synthetic release defaults to `data/demo_001/participants`. To use a
different synthetic release or include a real validate split, set either or
both variables to release roots (directories containing `manifest.json`):

    TRACKAN_SYNTHETIC_ROOT=/path/to/synthetic/participants TRACKAN_REAL_VALIDATE_ROOT=/path/to/real/participants uv run pytest tests/test_bytetrack_oracle.py -q

Both paths are optional and can be filled in on a machine that has the
releases. The loader provides boxes but not detection confidence; the sanity
test supplies confidence 1.0, while inference gets scores from YOLOX.
Appearance features are not required or used by ByteTrack. The release manifest
specifies 30 FPS and the loader validates it, though `Chunk` does not expose a
frame-rate field. The test and inference CLI use 30 FPS by default, and the CLI
can override it.

Describe the train and validate data in numbers (counts per split and wave,
box sizes and COCO size buckets, resolutions, motion and a constant
velocity baseline, box overlap):

    uv run python -m trackan.data.stats data/<wave>/participants

This writes runs/stats/report.md and histogram PNGs. runs/ is ignored by
git and the PNGs are built from official boxes, so keep them local. Only
the aggregate tables may be shared.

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

## Tracking

See [the tracking guide](src/trackan/track/README.md) for testing the tracking side:
tracking det files with ByteTrack or any other tracker, scoring the tracks
(HOTA, MOTA, IDF1), and the one-script Koa test. The baseline detectors
(data preparation and training) are in
[the baseline guide](src/trackan/track/baseline/README.md).

Files in `src/trackan/track/` were renamed; the old and new names are listed in
[Renamed files and commands](src/trackan/track/README.md#renamed-files-and-commands).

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


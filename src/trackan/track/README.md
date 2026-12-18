# Tracking pipeline: trackers, det files and scoring

This guide is for testing the **tracking side** of the pipeline: given
detections, assign track IDs and score them against ground truth (HOTA, MOTA,
IDF1). Detection itself belongs to another team's work; the hand-off between the
two is simple: **one MOT det file per sequence**
(`<sequence>.txt`, rows `frame,-1,left,top,width,height,conf`).

Anything can produce those det files:

- **Ground-truth boxes** (`run_tracker --from-release`): an oracle that shows the
  best any tracker can do on perfect detections. Use this first to check the
  tracking and scoring code itself.
- **The detections of any detector**, including another team's, once written in
  the det-file format (`write_detections` writes them for any model).
- **The baseline YOLOX detector** trained on FishTrack23 (one `fish` class),
  which gives realistic, imperfect detections to test trackers on. Its data
  preparation and training live in [`baseline/`](baseline/README.md); skip it if
  you already have det files.

`yolox_bytetrack` is an older one-step path that runs YOLOX and ByteTrack
together. Each sequence gets a fresh tracker. The IDs written are generated for
that run; they are not the official annotation IDs.

## Pipeline at a glance

Tracking side (needs only det files and a release for ground truth):

| Step | What | Command |
| --- | --- | --- |
| A | Det files: from ground truth, another detector, or the baseline | `run_tracker --from-release`, your own files, or `write_detections` |
| B | Track the detections with any tracker | `python -m trackan.track.run_tracker` (ByteTrack, `iou`, or your own) |
| C | Score the tracks | `python -m trackan.score.track` (HOTA, MOTA, IDF1) |

The baseline YOLOX detector (get FishTrack23, prepare it, train, write det files
with the trained model) is documented in [`baseline/README.md`](baseline/README.md).

## What is where

| File | What it does |
| --- | --- |
| `run_tracker.py` | Det files -> track files with any tracker (`trackan-run-tracker`). |
| `trackers.py` | Tracker interface, the `iou` and `bytetrack` built-ins, the plug-in loader, and the loop that drives a tracker over a sequence. |
| `write_detections.py` | Any detector -> det files (`trackan-write-detections`). |
| `detector_backends.py` | Detector interface and the YOLOX backend used by `write_detections`. |
| `sequences.py` | Shared helpers: ordered frames, `NAME=DIR` arguments, release chunk listing. |
| `yolox_bytetrack.py`, `yolox_bytetrack.sh` | Older fused YOLOX + ByteTrack path (`trackan-yolox-bytetrack`). |
| `run_tracking_test.slurm` | Koa runner: check, oracle, detect, track, score. |
| `convert_coco.sh` | Manifest release -> COCO JSON (not specific to tracking). |
| `baseline/` | The YOLOX baseline detector: data preparation, training, checkpoint. |

Scoring lives in `trackan.score.track` (`src/trackan/score/track.py`).

Dependencies run one way, and `tests/test_track_layout.py` enforces it:
`trackan.data` -> `sequences` -> `run_tracker`, `write_detections` and
`yolox_bytetrack`. `trackers` and `detector_backends` are leaves, nothing
imports `yolox_bytetrack`, and `baseline/` imports no tracking module.

## Before you start

You need:

- This project installed in a Python environment managed by `uv`. From the
  repository root, run `uv sync` to create/sync the project environment.
- For tracking with ByteTrack: the official ByteTrack/YOLOX code and its
  dependencies installed in the same environment. Follow the [ByteTrack installation
  instructions], including `cython_bbox`; `uv sync` alone does not install
  ByteTrack. ByteTrack's `yolox` package must be importable in the project
  environment.
- Only for the optional baseline detector: the Megvii YOLOX checkout, a custom
  experiment file and the pretrained checkpoint (see [Train on Koa](baseline/README.md#train-on-koa)).
  The `iou` tracker and scoring need neither ByteTrack nor YOLOX.

The project does not bundle ByteTrack or model weights. On an HPC system, follow
the cluster's instructions for loading Python and CUDA modules and requesting a
GPU allocation. Check whether compute nodes can access the network before
downloading anything there.

## Quick check of the tracking side

No detector is needed to test that tracking and scoring work. Track the
release's ground-truth boxes (an oracle) and score them; near-perfect scores
mean the code path is sound, and any drop is down to the tracker.

    python -m trackan.track.run_tracker --release-root /path/to/release \
      --split validate --from-release --tracker iou --out runs/tracks/oracle_iou
    python -m trackan.score.track --release-root /path/to/release \
      --split validate --tracks runs/tracks/oracle_iou

Then swap `--from-release` for `--detections DIR` (det files from any detector)
to see how a tracker copes with real, imperfect detections.

### Run the whole test on Koa with one script

`run_tracking_test.slurm` runs the tracking-side test end to end and prints a
summary table. Its stages are `check` (environment), `oracle` (ground-truth
boxes, must score near 1.0), `detect` (YOLOX det files, needs a GPU), `track`
(each tracker) and `score` (HOTA, MOTA, IDF1). Submit it from the repository
root:

    sbatch src/trackan/track/run_tracking_test.slurm /home/ansonl32/koa_scratch/runs/tracking-test

The argument is the output directory (default
`/home/ansonl32/koa_scratch/runs/tracking-test-<jobid>`). It creates:

    <out>/oracle/{tracks,scores}   ground-truth boxes tracked and scored
    <out>/dets/                    det files from the YOLOX model
    <out>/tracks/<tracker>/        track files per tracker
    <out>/scores/<tracker>.json    scores per tracker
    <out>/summary.txt              combined IDF1 / HOTA / MOTA table

Defaults match this guide's Koa paths (the `shard_4` release, the
`fishtrack23-env` Python, the YOLOX checkout and `best_ckpt.pth`). Override with
environment variables through `sbatch --export`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `RELEASE_ROOT` | `shard_4` of the clean data | Release root with `manifest.json` and the split to score. |
| `PYTHON_BIN` | `fishtrack23-env/bin/python` | Python with `trackan` installed (`uv sync --extra detect`). |
| `CHECKPOINT`, `EXP_FILE`, `YOLOX_REPO` | trained fish model | Used by the detect stage only; YOLOX goes on `PYTHONPATH` just for that stage. |
| `BYTETRACK_REPO` | unset | A ByteTrack checkout, on `PYTHONPATH` just for the `bytetrack` tracker. Also install `lap` and `cython_bbox` in the environment. Unset or broken: `bytetrack` is skipped and the other trackers still run. |
| `TRACKERS` | `iou bytetrack` | Trackers to run; `package.module:factory` works. |
| `STAGES` | `check oracle detect track score` | Stages to run, for example `"track score"` to re-track existing det files. |
| `ORACLE_MIN_IDF1` | `0.999` | The job fails if the release's own identities, scored as tracks, fall below this (a check of loading and scoring, not of a tracker). The IoU tracker on ground-truth boxes is also run as a reference without a gate. |
| `DETECT_ARGS` | none | Extra arguments for `trackan.track.write_detections`, such as `--conf 0.05`. |

For example, to include ByteTrack and re-run only tracking and scoring:

    sbatch --export=ALL,STAGES="track score",BYTETRACK_REPO=/home/ansonl32/ByteTrack \
      src/trackan/track/run_tracking_test.slurm /home/ansonl32/koa_scratch/runs/tracking-test

To try just the code path with no GPU (oracle only), run on a login or
interactive node:

    STAGES="check oracle" bash src/trackan/track/run_tracking_test.slurm /tmp/tracking-oracle

## Track from detections (any tracker)

`trackan.track.run_tracker` starts **after** detection: it reads per-frame
boxes (det files, or the ground truth), feeds them to a tracker and writes track
files. It needs the ordered frames (only for their size; ByteTrack never uses
pixels) and the boxes. It does not run a detector, so it works with the output
of any detection model, including another team's. (`yolox_bytetrack.sh` is the
older path that runs YOLOX and ByteTrack in one process and needs ByteTrack's
`yolox`.)

Boxes come from one of:

- `--detections DIR`: one MOT det file per sequence, `DIR/<sequence>.txt`, rows
  `frame,-1,left,top,width,height,conf` in original pixels. Frames without a
  row have no detections. Produce them with your detector, with
  [`trackan.track.write_detections`](#detector-plug-in-det-files-from-any-model) (any model,
  including the baseline YOLOX), or with
  `yolox_bytetrack.sh ... --save-detections DIR`, which also tracks with ByteTrack
  in the same run.
- `--from-release`: the release's ground-truth boxes with confidence 1.0, an
  oracle upper bound for a tracker.

Sequences are either the chunks of `--release-root` (names are chunk ids, so
the output scores directly against the same release) or
`--sequence NAME=IMAGE_DIR` (frames sorted by filename, detections in
`DIR/NAME.txt`).

    uv run python -m trackan.track.run_tracker \
      --release-root /home/ansonl32/koa_scratch/fishtrack23_clean/data/shard_4 \
      --split validate --detections runs/dets --tracker iou --out runs/tracks/iou

`--tracker` selects the algorithm:

| Tracker | Meaning |
| --- | --- |
| `bytetrack` (default) | ByteTrack (needs the ByteTrack `yolox` package). Options `--track-thresh`, `--track-buffer`, `--match-thresh`, `--fps`. |
| `iou` | Dependency-free baseline: Hungarian matching on box IoU, no motion model. Options `--iou-thresh`, `--max-age`, `--min-score`. |
| `package.module:factory` | Your own tracker. `factory(fps=..., **params)` returns a fresh tracker with `update(detections, image_hw, model_hw)` returning targets with `.track_id`, `.tlwh`, `.score` (the surface ByteTrack exposes). See `trackan/track/trackers.py`. |
| `passthrough` | No tracking: the det files already carry track ids (column 2 `>= 0`) and are written out unchanged, for tracks produced elsewhere. |

Each sequence gets a fresh tracker. Output is one MOT track file per sequence
(`frame,id,left,top,width,height,conf,-1,-1,-1`), the same format
`yolox_bytetrack.sh` writes. Add `--overwrite` to replace existing files.

## Evaluate tracking

`trackan.score.track` scores track files against ground truth with TrackEval and
prints HOTA, DetA, AssA, MOTA, IDF1 and ID switches per sequence and combined.
Matching is per frame by IoU against the ground truth, then identities are
compared across frames, so it scores both the boxes and the track IDs.

    uv run python -m trackan.score.track \
      --release-root /home/ansonl32/koa_scratch/fishtrack23_clean/data/shard_4 \
      --split validate --tracks runs/tracks/iou --json runs/scores/iou.json

- `--tracks DIR`: `DIR/<sequence>.txt` MOT track files, or a JSON file of
  records `{"sequence", "frame", "track_id", "bbox": [x, y, w, h]}` (optional
  `"score"`), so output from any tracker can be scored.
- Ground truth is built on the fly from `--release-root` (one or more release
  roots), or taken from an existing `gt/mot_challenge` folder with `--gt-root`
  (written by `python -m trackan.data.mot`).
- Sequence names must equal the release chunk ids (for example `0101`). Missing
  sequences are listed in the error. Only shard 4 has a `validate` split, so
  bare chunk ids are unique when scoring it.
- The `validate` split is also the YOLOX validation set that picks
  `best_ckpt.pth`, so scores on it are slightly optimistic; this release has no
  separate test split.

### How TrackEval reads the MOT files

What TrackEval (`trackeval/datasets/mot_challenge_2d_box.py`, commit 12c8791)
does with the files from `python -m trackan.data.mot`, and the settings that follow:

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
`load_release` to ByteTrack in the order the loader returns them, with
confidence 1.0 because ground-truth boxes stand in for detections. It checks
that every frame keeps one tracker ID per official fish, maps those IDs back
through `id_map.json`, writes output with `write_tracker`, and evaluates it
with TrackEval. The expected result is near-perfect HOTA, CLEAR MOTA and IDF1;
this is a pipeline sanity check, not a tracking result.

    scripts/build_synthetic.sh
    uv run pytest tests/test_bytetrack_oracle.py -q

The synthetic release defaults to `data/demo_001/participants`. To use another
synthetic release or a real validate split, set `TRACKAN_SYNTHETIC_ROOT` and/or
`TRACKAN_REAL_VALIDATE_ROOT` to release roots (directories containing
`manifest.json`). The loader gives boxes but no confidence; the manifest says
30 FPS and the loader checks it, and the test and inference CLI use 30 FPS by
default (the CLI can override it).

### Scoring check against the team's Document 04 scorer

The organizers publish no scorer, so the reference is CDC Document 04 and the team's reading of it,
`cdc.score.doc04` in CDC-Challenge-2026 (copied unmodified to `trackan/score/doc04_reference.py`,
commit `b7f4b10`). Both implement the same rules: eight IoU thresholds, one-to-one matching (most
matches, then largest IoU sum), counts pooled over frames, identity matching over the whole
sequence at IoU 0.5, counts pooled over sequences. What differs:

- **Image bounds.** A box is invalid, and a false positive, if it sticks out of the image at all, as
  in the team's scorer. Earlier runs and the frozen v1 scores allowed 0.5 px; `--bounds-tolerance 0.5`
  restores that. Tracker boxes are clipped to the image, so only detections can be affected.
- **Exactly 0.5.** TrackEval counts a pair as a match for IDF1 when IoU `>= 0.5 - eps`; the team's
  scorer compares with 0.5 exactly. A pair whose IoU is 0.5 on paper but 0.49999999999999994 in
  floating point is a match for us only. Real boxes almost never sit on the threshold.
- **Short or empty chunks.** Our tracking score leaves out chunks under 2 frames or without boxes
  (the competition extra chunks have 1 to 14 frames, Document 04 sequences have at least 30), so
  predictions in them are not counted as identity false positives. The cross-check lists how many.
- **Detection cut-off.** Our detection score uses a confidence cut-off (0.5); the team's scorer
  scores the boxes as submitted.
- HOTA, MOTA and DetA come from TrackEval and are not part of the official score.

Tests: `tests/test_doc04_parity.py` compares both scorers on random boxes with repeated ids, boxes
outside the image, empty and non-finite boxes. On Koa, `sbatch scripts/crosscheck_doc04.slurm` runs
both on the saved detections and tracks of the frozen baseline (CPU only) and writes
`$SCRATCH/runs/crosscheck/<baseline>/<split>/crosscheck.md` with SD and pooled IDF1 from ours, the
reference and the frozen file, and every chunk whose counts differ.

### End to end with the baseline detector on Koa

    SCRATCH=/home/ansonl32/koa_scratch
    SHARD=$SCRATCH/fishtrack23_clean/data/shard_4

    # 1. Write det files with the trained model (training environment, GPU node)
    PYTHONPATH=/home/ansonl32/YOLOX $SCRATCH/fishtrack23-env/bin/python -m trackan.track.write_detections \
      --release-root $SHARD --split validate --out $SCRATCH/runs/dets \
      --exp-file /home/ansonl32/YOLOX/exps/example/custom/yolox_s-fishtrack23.py \
      --checkpoint $SCRATCH/YOLOX_outputs/yolox_s-fishtrack23/best_ckpt.pth --device cuda:0

    # 2. Track the same det files with any tracker (an environment with ByteTrack for bytetrack)
    python -m trackan.track.run_tracker --release-root $SHARD \
      --detections $SCRATCH/runs/dets --tracker bytetrack --out $SCRATCH/runs/tracks/bytetrack
    python -m trackan.track.run_tracker --release-root $SHARD \
      --detections $SCRATCH/runs/dets --tracker iou --out $SCRATCH/runs/tracks/iou

    # 3. Score each tracker (the IDF1 column is Identity F1)
    python -m trackan.score.track --release-root $SHARD --tracks $SCRATCH/runs/tracks/bytetrack
    python -m trackan.score.track --release-root $SHARD --tracks $SCRATCH/runs/tracks/iou

For an upper bound on any tracker, track the ground-truth boxes
(`--from-release`) and score that; a tracker that cannot reach near-perfect
scores on perfect boxes loses identities for tracking reasons, not detector
reasons.

## Detector plug-in: det files from any model

`trackan.track.write_detections` is a small helper that writes det files; it is not the
detection project itself. It runs a detector over frame
sequences and writes one MOT det file per sequence (`<out>/<sequence>.txt`,
rows `frame,-1,left,top,width,height,conf`, original pixels). It imports no
tracker, so it runs in whichever environment the model needs; for the YOLOX
model trained here that is the **training environment** with the Megvii YOLOX
checkout on `PYTHONPATH`. It applies YOLOX's own evaluation preprocessing, so
the detector sees the same inputs as at training time. Tracking and scoring then
use the det files, in any environment (for example one with ByteTrack).

Sequences are the chunks of `--release-root` (named by chunk id, so they score
against the same release) or `--sequence NAME=IMAGE_DIR`.

    PYTHONPATH=/home/ansonl32/YOLOX \
      /home/ansonl32/koa_scratch/fishtrack23-env/bin/python -m trackan.track.write_detections \
      --release-root /home/ansonl32/koa_scratch/fishtrack23_clean/data/shard_4 \
      --split validate --out /home/ansonl32/koa_scratch/runs/dets \
      --exp-file /home/ansonl32/YOLOX/exps/example/custom/yolox_s-fishtrack23.py \
      --checkpoint /home/ansonl32/koa_scratch/YOLOX_outputs/yolox_s-fishtrack23/best_ckpt.pth \
      --device cuda:0

Run it on a GPU node. It prints progress every few seconds. `--skip-existing`
continues an interrupted run, and `--overwrite` replaces existing files. Leave
`--conf` at the experiment's low default (about 0.01) unless you have a reason:
saved low-confidence boxes let the tracker choose its own threshold later
(ByteTrack uses low-score boxes in a second matching pass).

| Option | Default | Meaning |
| --- | --- | --- |
| `--release-root ROOT [...]` / `--sequence NAME=DIR` | one required | Chunks of a release, or named frame directories. |
| `--split SPLIT` | `validate` | Release split to detect. |
| `--out DIR` | Required | Directory for the det files. |
| `--detector NAME` | `yolox` | `yolox` or `package.module:factory` (any model). |
| `--exp-file`, `--checkpoint` | Required for `yolox` | Experiment file and checkpoint. |
| `--device`, `--conf`, `--nms`, `--test-size`, `--fp16` | Experiment / `cpu` | YOLOX settings. |
| `--param KEY=VALUE` | None | Extra argument for a custom detector factory (repeatable). |

### Use another model

A detector is any object with `detect(image) -> boxes`: the image is a BGR
`(H, W, 3)` uint8 array and the boxes are an `(N, 5)` float array of
`x1, y1, x2, y2, score` in original pixels. Point `--detector` at a factory that
returns one, and pass its arguments with `--param`:

    # my_models.py
    def make(weights, device="cpu", **params):
        return MyDetector(weights, device)

    python -m trackan.track.write_detections --release-root ... --out runs/dets \
      --detector my_models:make --param weights=model.pt --param device=cuda:0

The det files are the hand-off: everything after them is model-independent.

## Older fused path: YOLOX + ByteTrack (`yolox_bytetrack`)

`yolox_bytetrack` runs YOLOX and ByteTrack together in one process, so it needs
ByteTrack's own `yolox` package for both. The det-file route above
([`write_detections`](#detector-plug-in-det-files-from-any-model) then
[`run_tracker`](#track-from-detections-any-tracker)) keeps the two apart and is
the recommended path.

### Input frames

Each `--sequence` points to a directory with image files directly inside it.
Supported extensions are `.bmp`, `.jpeg`, `.jpg`, `.png`, and `.webp`.
Filenames are sorted lexically, so use zero-padded frame numbers:

    images/
      000001.jpg
      000002.jpg
      000003.jpg

Use a separate directory for every continuous video or chunk. The tracker
starts over for each directory and cannot carry an identity between sequences.
Inference reads images only; it does not read label files, annotations,
ground-truth boxes, or starting track IDs. In the Google Drive release each
chunk's `images/` folder is one sequence.

### Run

Run `yolox_bytetrack.sh` with one `--sequence NAME=IMAGE_DIRECTORY` for each
independent video or chunk:

    bash src/trackan/track/yolox_bytetrack.sh \
      --sequence chunk_001=data/demo_001/participants/train/chunk_001/images \
      --out runs/tracks/demo \
      --exp-file /path/to/ByteTrack/exps/example/mot/yolox_x_mix_det.py \
      --checkpoint /mnt/lustre/koa/scratch/<user_name>/fish_yolox.pth \
      --device cuda:0

The experiment file must match the checkpoint's architecture and class count.

### Track with the fish model trained on Koa

Use the same experiment file as training so the architecture and
`num_classes = 1` match. YOLOX writes checkpoints to
`<output_dir>/<exp_name>/`, so with the training script's output directory the
fish checkpoint is normally
`/home/ansonl32/koa_scratch/YOLOX_outputs/yolox_s-fishtrack23/best_ckpt.pth`
(or `latest_ckpt.pth`); confirm the exact path on Koa. Run from the repository
root with a GPU allocated:

    bash src/trackan/track/yolox_bytetrack.sh \
      --sequence shard4_0101=/home/ansonl32/koa_scratch/fishtrack23_clean/data/shard_4/validate/0101/images \
      --out /home/ansonl32/koa_scratch/tracks \
      --exp-file /home/ansonl32/YOLOX/exps/example/custom/yolox_s-fishtrack23.py \
      --checkpoint /home/ansonl32/koa_scratch/YOLOX_outputs/yolox_s-fishtrack23/best_ckpt.pth \
      --device cuda:0

Two things to watch:

- `trackan-yolox-bytetrack` imports `yolox.tracker.byte_tracker`, which exists only in
  ByteTrack's `yolox` package, not in the Megvii checkout at
  `/home/ansonl32/YOLOX`. Both install as `yolox`, so the environment that runs
  `trackan-yolox-bytetrack` must resolve `yolox` to ByteTrack's copy (do not put
  `/home/ansonl32/YOLOX` on `PYTHONPATH` for inference).
- Chunk ids restart in every shard, so name sequences with the shard, for
  example `shard4_0101`, to keep output names unique. To score the output, name
  sequences by bare chunk id (`0101`) instead; see [Evaluate
  tracking](#evaluate-tracking).

### Inference options

| Option | Default | Meaning |
| --- | --- | --- |
| `--sequence NAME=IMAGE_DIRECTORY` | Required; repeatable | Sequence name for the output file and its ordered frame directory. Names must be unique simple filenames. |
| `--out DIR` | Required | Directory for one MOTChallenge `.txt` output per sequence. |
| `--exp-file FILE` | Required | YOLOX experiment Python file matching the checkpoint. |
| `--checkpoint FILE` | Required | YOLOX checkpoint file. |
| `--device DEVICE` | `cpu` | PyTorch device, such as `cpu` or `cuda:0`. |
| `--overwrite` | Off | Replace existing output files for the requested sequences. |
| `--fps N` | `30` | Sequence frame rate passed to ByteTrack; must be positive. |
| `--conf VALUE` | Experiment setting | Override YOLOX detection confidence threshold. |
| `--nms VALUE` | Experiment setting | Override YOLOX non-maximum suppression threshold. |
| `--test-size N` | Experiment setting | Override inference input size with a square `N × N` size. |
| `--track-thresh VALUE` | `0.5` | ByteTrack detection threshold for starting tracks. |
| `--track-buffer N` | `30` | Number of frames to keep lost tracks available for matching. |
| `--match-thresh VALUE` | `0.8` | ByteTrack matching threshold. |
| `--save-detections DIR` | Off | Also save the YOLOX detections per sequence (MOT det files) so trackers can be re-run later; see [Track from detections](#track-from-detections-any-tracker). |

Each output file contains MOTChallenge rows with columns
`frame,id,left,top,width,height,confidence,-1,-1,-1`. Track IDs are local to
that sequence. Frames without detections still advance the tracker; misses or
tracker filtering can leave gaps in the output.

## Interpreting results

ByteTrack uses motion and bounding-box overlap; the standard implementation
does not use a fish appearance or re-identification model. The output IDs are
generated tracker IDs, not official `track_id` values. For TrackEval, place the
sequence result under
`TRACKERS_FOLDER/CDC-<split>/<tracker>/data/<sequence>.txt` alongside the
matching ground truth generated by `trackan.data.mot`.

## Convert release data to COCO (manifest-based)

`convert_coco.sh` is a wrapper for the project's `coco.py` converter, separate
from the YOLOX preparation above. It runs `python -m trackan.data.coco` with `uv`
from the repository root and forwards the arguments unchanged.

Each release root must contain a `manifest.json`. The manifest must reference
chunk directories containing `annotations.json` and an `images/` directory
with the referenced image files. Annotation records provide per-image
bounding boxes and track IDs.

    bash src/trackan/track/convert_coco.sh data/wave_1/participants --out runs/coco

By default, the converter writes one COCO JSON file per selected split, such
as `train.json` and `validate.json`, under the output directory. It does not
copy images in this format. With `--rfdetr`, it writes a directory per selected
split (normally `train/` and `valid/`) containing symlinked images and
`_annotations.coco.json`.

| Option | Default | Meaning |
| --- | --- | --- |
| `ROOT [ROOT ...]` | Required | One or more release roots containing `manifest.json`. |
| `--out DIR` | Required | Directory for generated COCO JSON and, with `--rfdetr`, image links. |
| `--splits SPLIT [...]` | `train validate` | Include selected splits: `train`, `validate`, or `test`. |
| `--waves WAVE [...]` | All waves | Keep only the named waves when roots contain multiple waves. |
| `--exclude ID [...]` | None | Exclude chunk, recording, or video IDs. |
| `--rfdetr` | Off | Write RF-DETR split folders (normally `train/` and `valid/`) with linked images and COCO annotations. |
| `--overwrite` | Off | Replace existing COCO output at the destination. |

Pass roots before the options, for example:

    bash src/trackan/track/convert_coco.sh data/wave_1/participants data/wave_2/participants --splits train validate --out runs/coco

## Renamed files and commands

Files in `src/trackan/track/` were renamed so each name says what the file does.
Old names no longer work.

| Old | New |
| --- | --- |
| `track_detections.py` (`trackan.track.track_detections`, `trackan-track-dets`) | `run_tracker.py` (`trackan.track.run_tracker`, `trackan-run-tracker`) |
| `detect.py` (`trackan.track.detect`, `trackan-detect`) | `write_detections.py` (`trackan.track.write_detections`, `trackan-write-detections`) |
| `detectors.py` (`trackan.track.detectors`) | `detector_backends.py` (`trackan.track.detector_backends`) |
| `inference.py` (`trackan.track.inference`, `trackan-track`) | `yolox_bytetrack.py` (`trackan.track.yolox_bytetrack`, `trackan-yolox-bytetrack`) |
| `run_inference.sh` | `yolox_bytetrack.sh` |
| `test_tracking.slurm` | `run_tracking_test.slurm` |
| `convert_fishtrack23.py` / `.slurm` | `baseline/convert_viame_dive.py` / `.slurm` |
| `prepare_fishtrack23_yolox.py` (`trackan.track.prepare_fishtrack23_yolox`) | `baseline/prepare_drive_release.py` (`trackan.track.baseline.prepare_drive_release`) |
| `train_fishtrack23.slurm` | `baseline/train_yolox.slurm` |
| `get_YOLOX_model.sh` | `baseline/get_yolox_checkpoint.sh` |
| `yolox_s.py` | `baseline/example_exp_yolox_s.py` |
| (new) | `sequences.py` |

Helpers moved with them: `image_paths`, `parse_sequence_arg` (was
`_sequence_arg`) and `release_chunks` (was `detect.release_sequences`) are in
`sequences.py`; `load_bytetrack` (was `_load_bytetrack`) and `track_sequence`
are in `trackers.py`; in `run_tracker.py`, `release_inputs` and `image_inputs`
were `release_sequences` and `image_sequences`.

Commands that changed:

| Old | New |
| --- | --- |
| `python -m trackan.track.track_detections ...` | `python -m trackan.track.run_tracker ...` |
| `python -m trackan.track.detect ...` | `python -m trackan.track.write_detections ...` |
| `python -m trackan.track.prepare_fishtrack23_yolox ...` | `python -m trackan.track.baseline.prepare_drive_release ...` |
| `bash src/trackan/track/run_inference.sh ...` / `trackan-track ...` | `bash src/trackan/track/yolox_bytetrack.sh ...` / `trackan-yolox-bytetrack ...` |
| `sbatch src/trackan/track/train_fishtrack23.slurm ...` | `sbatch src/trackan/track/baseline/train_yolox.slurm ...` |
| `sbatch src/trackan/track/convert_fishtrack23.slurm ...` | `sbatch src/trackan/track/baseline/convert_viame_dive.slurm ...` |
| `sbatch src/trackan/track/test_tracking.slurm ...` | `sbatch src/trackan/track/run_tracking_test.slurm ...` |
| `bash src/trackan/track/get_YOLOX_model.sh ...` | `bash src/trackan/track/baseline/get_yolox_checkpoint.sh ...` |

Tests were renamed to match: `test_track_detections.py` -> `test_run_tracker.py`,
`test_track_detect.py` -> `test_write_detections.py`, `test_track_inference.py`
-> `test_yolox_bytetrack.py`, `test_track_pipeline.py` ->
`test_bytetrack_oracle.py`, `test_prepare_fishtrack23_yolox.py` ->
`test_prepare_drive_release.py`.

Unchanged: `convert_coco.sh`, `trackan.score.track` (`trackan-score-track`), and the
files in `scripts/`. After pulling, run `uv sync --extra detect` so the renamed
commands are reinstalled (the `python -m ...` forms work without it).

[ByteTrack installation instructions]: https://github.com/FoundationVision/ByteTrack#installation

## Comparing detectors

`run_tracking_test.slurm` runs every detector in `DETECTORS` (default `yolox rfdetr`) through
the same tracker(s) and scores each: det files, tracks and scores go to
`<OUT_DIR>/<detector>/{dets,tracks,scores}`, and `<OUT_DIR>/summary.txt` has one row per
`detector/tracker` (plus the `oracle` upper bound). Set `CHECKPOINT`/`EXP_FILE` for YOLOX and
`RFDETR_CHECKPOINT` for RF-DETR; run one detector with `DETECTORS=rfdetr`. The default tracker
is ByteTrack; RF-DETR and YOLOX scores differ in scale, so check `track_thresh` for each.

### Choosing and adding trackers

`TRACKERS` (and `run_tracker --tracker`) accepts:

| Spec | What it is |
| --- | --- |
| `bytetrack` | ByteTrack from the external checkout (`BYTETRACK_REPO`). |
| `iou` | Dependency-free IoU baseline. |
| `boxmot:<name>` | A [boxmot](https://github.com/mikel-brostrom/boxmot) tracker: `ocsort`, `bytetrack`, `botsort`, ... Install with `uv sync --extra trackers`. boxmot is AGPL-3.0 licensed. |
| `package.module:factory` | Your own tracker (see `trackan/track/trackers.py`). |

Settings for one tracker go in `--tracker-param KEY=VALUE` (repeatable, boxmot's own option
names for `boxmot:` trackers). In the SLURM script use `TRACKER_ARGS` for all trackers or
`TRACKER_ARGS_<name>` for one, for example:

    TRACKERS="bytetrack boxmot:ocsort" \
    TRACKER_ARGS_boxmot_ocsort="--tracker-param max_age=60 --tracker-param min_hits=1" \
    sbatch src/trackan/track/run_tracking_test.slurm $SCRATCH/runs/compare

By default `boxmot:` trackers run motion-only: they get a blank image of the right size, and
BoT-SORT's camera-motion compensation and re-ID are off. `--tracker-param use_cmc=true` hands it
the real frames.

#### Your own tracker

A tracker is any object with `update(detections, image_hw, model_hw)` that returns targets with
`.track_id`, `.tlwh` (left, top, width, height) and `.score`. `detections` is `(N, 5)`:
`x1, y1, x2, y2, score`. A new one is built for every chunk by `factory(fps=..., **params)`.

If it needs pixels, set `needs_frames = True`. It is then called as
`update(detections, image_hw, model_hw, image=frame)`, with `frame` an `(H, W, 3)` uint8 array in
**BGR** order. `trackan.track.trackers.crops(frame, boxes)` cuts out the boxes.

1. Copy `trackan/track/template_tracker.py`, which matches like `iou` and already receives crops.
2. Add your model where it says `YOUR MODEL GOES HERE`.
3. Run it with `TRACKERS="iou your.module:factory"` on saved detections, so both rows use the same
   boxes and scoring. For a module outside this repository, add its folder to `PYTHONPATH`.

**Use the same confidence cut-off for every tracker.** `iou` and the template keep every detection
unless told otherwise (`min_score=0`), and your own tracker does whatever it is written to do. The
recorded baselines use 0.3. In the SLURM script, set it per tracker, replacing every character
that is not a letter or digit in the spec with `_`:

    TRACKERS="iou your.module:factory"     TRACKER_ARGS_iou="--tracker-param min_score=0.3"     TRACKER_ARGS_your_module_factory="--tracker-param min_score=0.3" 
On comp-validate with RF-DETR, leaving it out drops `iou` from IDF1 60.7 to 24.5.

A model that detects and tracks together does not fit this interface. Have it write one MOT track
file per chunk, `<chunk id>.txt` with rows `frame,id,left,top,width,height,conf,-1,-1,-1`, and
score the folder with `python -m trackan.score.track --release-root ROOT --tracks DIR`. Keep
boxes inside the image: a box outside it counts as a false positive.

#### Compare with the frozen baseline

`baselines/v1/config.json` fixes the baseline: splits, detectors, trackers and their arguments.
Freeze each split once, from the detections of a finished run (finished files are skipped, so a
stopped job can be restarted):

    python -m trackan.score.baseline freeze --name comp-extra --release-root $ROOT       --dets-run $SCRATCH/runs/comp-extra-e10 --base $SCRATCH/runs/baseline-v1
    python -m trackan.score.baseline table --base $SCRATCH/runs/baseline-v1 --out BASELINE.md

Every frozen split also holds `oracle` results, the same trackers on ground-truth boxes, which
show what the tracker loses when detection is perfect. `freeze` makes them; for a split frozen
before they existed, add them without touching its other results:

    python -m trackan.score.baseline oracle --name comp-extra --release-root $ROOT       --base $SCRATCH/runs/baseline-v1

Then test a tracker against it, on the same detections and scoring:

    python -m trackan.score.compare --base $SCRATCH/runs/baseline-v1 --name comp-extra       --release-root $ROOT --dets-run $SCRATCH/runs/comp-extra-e10       --tracker my.module:factory --out $SCRATCH/runs/compare/mine-extra

Your tracker gets only boxes with confidence 0.3 or more unless you pass `--no-score-filter`.
`comparison.md` gives the pooled IDF1 difference to each baseline with a 95% interval from
resampling recordings, and a verdict (none with fewer than 10 recordings). It always runs your
tracker on ground-truth boxes too and reports that as the `oracle` section.

`ft23-validate` is split by recording into a `tune` and a `holdout` half (fixed by a hash of the
recording id). Tune on `tune`, and read `holdout` sparingly: only it gives a verdict. Do not train
a tracker on the holdout recordings. `comp-extra` has too few recordings for a verdict; use it to
see whether a gain also shows on competition footage. The baseline's own settings were chosen
using all of FishTrack23.

#### Where identities are lost

`trackan.score.errors` reads the baseline's saved BoT-SORT tracks, for each detector and for the
oracle, on the `tune` half only. It splits the lost identity matches into wrong identity, no track
box, weak detection, box nearby (a badly placed one) and nothing there, and flags each ID switch (detection gap, overlap, annotation
gap, old ID on a false box), also by fish size. On Koa, from the repository root:

    sbatch scripts/error_analysis.slurm      # adds the oracle baselines first; CPU only

The report is `$SCRATCH/runs/errors/botsort-ft23-tune/errors.md`. The script's header shows how
to run it on a baseline v2.

**Result on baseline v1** (249 tune chunks, before "no detection" was split in two):

| | RF-DETR Small | YOLOX-S | oracle |
|---|---|---|---|
| IDF1 | 60.04 | 60.58 | 99.92 |
| ID switches | 68 | 103 | 3 |
| wrong identity, share of lost matches | 4% | 4% | 81% of 75 |
| no or weak detection, share of lost matches | 90% | 91% | 0% |

The rule was to train a fish re-ID model only if wrong identity reached 33%, so none is trained.
Boxes under 32x32 px are 35% of fish boxes but 66 to 71% of the fish with no detection.

**Result on baseline v2** (same 249 tune chunks; oracle IDF1 99.92, 75 lost matches, 81% of them
wrong identity):

| | RF-DETR Small | RF-DETR-L base | RF-DETR-L comp | YOLO26-X |
|---|---|---|---|---|
| IDF1 | 60.04 | 65.12 | 62.72 | 22.87 |
| lost identity matches | 34,330 | 29,777 | 29,214 | 62,715 |
| wrong identity | 4% | 4% | 4% | 2% |
| weak detection or no track box | 16% | 26% | 23% | 5% |
| box nearby | 32% | 31% | 31% | 16% |
| nothing there | 48% | 38% | 42% | 78% |
| identity matched, under 32x32 px | 22% | 34% | 34% | 1% |
| identity matched, 32x32 to 96x96 px | 74% | 78% | 79% | 35% |
| identity matched, over 96x96 px | 84% | 82% | 83% | 36% |

RF-DETR-L loses more matches than RF-DETR Small to weak detections and untracked boxes, so lower
tracker thresholds (tried on `tune`) might recover some; not tested. YOLO26-X finds 30% of fish at
confidence 0.05 (3% under 32x32 px), and its best boxes are about 0.8 times the label width and
height; why is not yet known.

#### Why the detectors miss fish

`sbatch scripts/diagnose.slurm` (CPU) runs `trackan.score.diagnose` on the baseline's saved
detections (FishTrack23 tune half and the competition `extra` chunks; the `report` split is
refused). It prints recall by confidence floor (0.05 to 0.5), IoU threshold (0.1 to 0.75) and fish
size, the median size of the best box relative to the label, recall for hand-labeled against
interpolated labels (when `annotations.json` has the `interpolated` flag), and the boxes that match
no fish by confidence and size. Read it as: recall at floor 0.05 far above floor 0.5 means the
fish are found but scored low; recall that jumps at IoU 0.3 means misplaced boxes or loose labels;
a gap between hand-labeled and interpolated labels means label drift; near-zero recall under
32x32 even with every box means scale. `GALLERY=40` (default, FishTrack23 only) saves crops of the
most confident false boxes and of missed fish under `$SCRATCH/runs/diagnose/<baseline>/ft23-validate/gallery`.

#### Running the team's models and tracker as the team does

The team's repository (`CDC-Challenge-2026`) runs its models like this, and
`sbatch scripts/reproduce_team.slurm` does the same here, then checks the result against the
numbers the team publishes (it needs the team's `perframe_heldout.pth`, `RFDETR_TEAM=...`):

| | team | here |
|---|---|---|
| Chunks | competition validate: 6 tune chunks in 3 folds, held out 0306 and 0507; a model is scored only on chunks it was not trained on | `--chunks 0306 0507` (any chunk list works in `write_detections`, `run_tracker`, `score.track`, `score.detect` and in a baseline split's `"chunks"`) |
| RF-DETR-L | `RFDETRLarge`, 864 px, whole frame, batches of 8, scores 0.1 and up, PIL RGB, boxes not clipped | `--detector rfdetr_team --checkpoint perframe_heldout.pth` |
| YOLO26-X | one-to-many head with NMS, 960 px, iou 0.7, `max_det` 300, floor 0.01 | `--detector yolo26 --test-size 960 --conf 0.01` |
| Tracker | supervision 0.30.6 ByteTrack, defaults, activation threshold nested over 0.30 to 0.70 (held out: 0.65), a fresh tracker per chunk | `--tracker trackan.track.team_bytetrack:factory --tracker-param threshold=0.65` (code in `track/sv_bytetrack`, copied from the team) |
| Score | detection F1 of the tracked boxes and pooled IDF1 with `cdc.score.doc04` | `python -m trackan.score.reproduce`: the same, from the team's scorer and from ours |

**Is our pipeline the team's?** `python -m trackan.score.compare_team --team-src TEAM/src ...` imports
the team's own functions (an export of `CDC-Challenge-2026` `main`, `git archive origin/main src/cdc`)
and runs them next to ours on the same inputs. On the public demo release and on a made-up release
with edge cases (boxes sticking out, gaps, weak boxes), checked 2026-12-11 against `main` at
`f35fe92`:

| Stage | Result |
|---|---|
| 1 ByteTrack: ids and boxes after clean-up, thresholds 0.30 to 0.70 | identical (difference 0) |
| 2 gap filling | identical |
| 3 box clean-up (2000 boxes in, across and outside the image) | identical |
| 4 tracking score: the team's `score_tracking`, the team scorer copy, our scorers | identical |
| 5 detector post-processing with a stand-in model (floor 0.1, batch 8, box order) | identical |
| 6 settings (tracker defaults, model layout 864/54/16, floor 0.1, thresholds) | identical |
| 7, 8 the real RF-DETR-L model, and end to end | not yet run: `sbatch scripts/compare_team_koa.slurm` |

`tests/test_compare_team.py` runs the same check (set `CDC_TEAM_SRC`) and also fails when our
tracker is changed. Until stages 7 and 8 have run on Koa, only the code around the model is
confirmed to match, not the model's outputs. YOLO26-X has no team command on `main`, so it is
compared only through the published numbers.

Published numbers: RF-DETR-L held out, detection F1 0.943 and IDF1 0.989; six tune chunks 0.911 and
0.942; YOLO26-X after ByteTrack (mean of three seeds) tune pooled 0.911, held out 0.961. The check
passes when the team scorer's number is within 0.002 of the published one.
`python -m trackan.data.stats ROOT --list` tells which chunks of a release have all their images.
The models of baseline v1 and v2 were not run this way (tiles, other floors, FishTrack23 images), so
their numbers do not compare with the team's.

#### YOLO26-X and RF-DETR-L

The weight paths are under [Where things are on Koa](#where-things-are-on-koa). Make their
environment once, then submit, naming the YOLO26-X weights you want (default `seed0/heldout`):

    bash scripts/setup_detx_env.sh                        # once, on a login node
    sbatch scripts/detect_x.slurm                         # seed0/heldout
    sbatch scripts/detect_x.slurm seed2/heldout           # another model
    sbatch scripts/detect_x.slurm seed0/heldout seed1/heldout

Choices are `seed<0-2>/<heldout|fold0|fold1|fold2>`; the weights' own README says the folds are
for cross-validation only. Each selection is frozen, with oracle rows, into
`$SCRATCH/runs/baseline-v2-<selection>`; pass its `config.json` as `--config` to `compare` and
`errors`.

Before trusting the numbers:

- Only FishTrack23 is run. The YOLO26-X `heldout` models trained on the competition supplement
  (`extra`) and on most labeled competition validate chunks.
- Which videos the RF-DETR-L checkpoints trained on is unverified, so their holdout scores may
  be inflated.
- RF-DETR-L runs on 704 px tiles with 20% overlap (`--param tile=704`), because that is how its
  training set is named. Check the two-chunk scores at the top of the job log.

#### Re-ID

BoT-SORT can use appearance: add `--tracker-param use_embeddings=true` (and optionally
`reid_model=...`, `reid_device=cuda:0`). To compare with the frozen motion-only BoT-SORT, keep its
thresholds and pass `--no-score-filter`, because the frozen run saw every box:

    python -m trackan.score.compare --base $SCRATCH/runs/baseline-v1 --name ft23-validate       --release-root $SCRATCH/fishtrack23_clean/data/shard_4       --dets-run $SCRATCH/runs/ft23-validate-e10 --no-score-filter --tracker boxmot:botsort       --tracker-param track_high_thresh=0.3 --tracker-param track_low_thresh=0.1       --tracker-param new_track_thresh=0.3 --tracker-param use_embeddings=true       --tracker-param reid_device=cuda:0 --out $SCRATCH/runs/compare/botsort-reid-ft23

The default model is trained on people, not fish.

On Koa, fetch the weights once and pass their **full path**. Two things stop boxmot doing this
itself there: its downloader fails with the installed `gdown` (`unexpected keyword argument
'fuzzy'`), and its built-in model name looks for `models/` under the folder you run from. Keep the
file name, which is how boxmot picks the preprocessing:

    mkdir -p $SCRATCH/reid_models
    curl -L -o $SCRATCH/reid_models/osnet_x0_25_msmt17.pt       "https://drive.google.com/uc?export=download&id=1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF"
    ls -lh $SCRATCH/reid_models      # about 3 MB; a few KB means a web page came back

The link is the OSNet authors' MSMT17 file, as listed in BoxMOT's model catalog; the sources are
under [Third-party models](../../../README.md#third-party-models).

Then submit from the repository root, on a node where `$PY` works (`NAME=comp-extra` for
competition extra, `CONTROL=0` to skip the rerun without re-ID):

    sbatch --export=ALL,REID_MODEL=$(readlink -f $SCRATCH/reid_models/osnet_x0_25_msmt17.pt)       scripts/reid_e0.slurm

**Result on FishTrack23** (job 15753016): this person model made BoT-SORT worse. Held-out pooled
IDF1 went from 56.9 to 52.1 with RF-DETR and from 55.5 to 52.8 with YOLOX, with boxmot's default
appearance settings. The job took just under 3 hours and used about 5% of the GPU.

**Fish re-ID experiment** (branch `reid-fish`; results for the small detectors below, for the team's detectors under "Team detectors"). Models: MegaDescriptor
(Čermák et al., WACV 2024, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), see
[Third-party models](../../../README.md#third-party-models)) pretrained and fine-tuned, and OSNet
fine-tuned. All commands run on Koa from `/home/ansonl32/tracking-analysis`.

1. Once, on the login node (compute nodes may have no internet):

       SCRATCH=/home/ansonl32/koa_scratch
       PY=$SCRATCH/fishtrack23-env/bin/python
       $PY -c "import timm" || $PY -m pip install "timm>=1.0"
       for size in L T; do
         HF_HOME=$SCRATCH/hf $PY -c "import timm; timm.create_model('hf-hub:BVRA/MegaDescriptor-$size-224', pretrained=True, num_classes=0)"
       done

2. Test the pretrained models (independent of the training below):

       sbatch --export=ALL,REID_MODEL=hf-hub:BVRA/MegaDescriptor-L-224 scripts/reid_e0.slurm
       sbatch --export=ALL,REID_MODEL=hf-hub:BVRA/MegaDescriptor-T-224 scripts/reid_e0.slurm

   **Result:** both made BoT-SORT worse, with the 95% interval below zero. Held-out pooled IDF1,
   against 56.9 (RF-DETR Small) and 55.5 (YOLOX-S) without re-ID: L 52.0 and 52.9, T 51.9 and 53.0.

3. Cut the training crops (FishTrack23 `train` splits only; recordings that also appear in
   `shard_4/validate` are left out), then fine-tune both models:

       sbatch scripts/reid_prepare.slurm
       cat /home/ansonl32/koa_scratch/reid_crops/summary.json   # when it has finished
       sbatch scripts/reid_train.slurm

   `reid_models/*.json` holds the held-out rank-1 and mAP per epoch, epoch 0 being the starting
   weights.

4. Track with the fine-tuned weights:

       sbatch --export=ALL,REID_MODEL=/home/ansonl32/koa_scratch/reid_models/osnet_x0_25_fish.pt scripts/reid_e0.slurm
       sbatch --export=ALL,REID_MODEL=/home/ansonl32/koa_scratch/reid_models/megadescriptor_t_fish.pt scripts/reid_e0.slurm

Each run writes `runs/compare/botsort-reid-<model>-ft23-validate/reid/comparison.md`, against
motion-only BoT-SORT with `oracle` rows. A model is adopted only if the `holdout` verdict is
"better". If appearance thresholds are tuned, choose them on `tune` before reading `holdout`.
An identity is one track of one chunk, so a model learns only to separate fish seen close in time.

**Fine-tuning result** (10 epochs on 42,603 crops; scored on 5,070 crops from set-aside training
recordings, searching within the same chunk):

| | mAP before / after | rank-1 before / after |
|---|---|---|
| OSNet x0.25 | 88.6 / 95.2 | 94.2 / 98.1 |
| MegaDescriptor-T | 84.3 / 94.0 | 91.8 / 97.6 |

**Appearance cutoff test.** BoT-SORT accepts an appearance match when the distance is
below `appearance_thresh` (default 0.62). This tries lower values with MegaDescriptor-T, on the
`tune` half only:

    for c in 0.4 0.25 0.1; do sbatch --export=ALL,CUTOFF=$c scripts/reid_cutoff.slurm; done

Reports are `runs/compare/botsort-reid-cutoff<value>-MegaDescriptor-T-224-tune/comparison.md`.
The rule, fixed before any result: pick the value with the highest tune IDF1 averaged over the two
detectors. Only if it beats motion-only BoT-SORT there (60.04 RF-DETR Small, 60.58 YOLOX-S,
averaged), run it once with `CUTOFF=<value>,HALF=holdout`; otherwise appearance adds nothing with
this model. `holdout` was already read at 0.62, so a later verdict is weaker.

**Result** (tune-half IDF1; oracle 99.92 at every setting):

| Cutoff | RF-DETR Small | YOLOX-S | average |
|---|---|---|---|
| no re-ID | 60.04 | 60.58 | 60.31 |
| 0.62 | 54.33 | 57.23 | 55.78 |
| 0.4 | 54.29 | 57.31 | 55.80 |
| 0.25 | 54.24 | 56.95 | 55.60 |
| 0.1 | 54.06 | 56.87 | 55.47 |

No cutoff beat motion only, so `holdout` was not read. Then three more `tune` runs (cutoff 0, which
accepts no appearance match, and the two fine-tuned models at the default cutoff):

    M=/home/ansonl32/koa_scratch/reid_models
    sbatch --export=ALL,CUTOFF=0 scripts/reid_cutoff.slurm
    sbatch --export=ALL,CUTOFF=0.62,REID_MODEL=$M/osnet_x0_25_fish.pt scripts/reid_cutoff.slurm
    sbatch --export=ALL,CUTOFF=0.62,REID_MODEL=$M/megadescriptor_t_fish.pt scripts/reid_cutoff.slurm

| `tune` IDF1 | RF-DETR Small | YOLOX-S | average | ID switches vs motion only |
|---|---|---|---|---|
| no re-ID | 60.04 | 60.58 | 60.31 | |
| cutoff 0, MegaDescriptor-T | 58.21 | 60.24 | 59.23 | +8 / +8 |
| cutoff 0.62, MegaDescriptor-T pretrained | 54.33 | 57.23 | 55.78 | |
| cutoff 0.62, OSNet x0.25 fish-trained | 54.67 | 57.62 | 56.15 | +100 / +104 |
| cutoff 0.62, MegaDescriptor-T fish-trained | 54.62 | 57.52 | 56.07 | +92 / +103 |

Oracle is 99.92 in all three. What this shows:

- Cutoff 0 is within 0.3 of motion only for YOLOX-S (not significant) and 1.8 below for RF-DETR
  Small, so the integration is sound and appearance matching causes nearly all of the loss.
- Cutoff 0.1 already loses about 4 points, so many different fish are closer than 0.1 in appearance
  and are matched wrongly.
- Fish training adds only 0.3 to 0.4 IDF1 at the default cutoff. The fine-tuned OSNet was also run
  at 0.4, 0.25 and 0.1 (below). No run beats motion only on the `tune` half, so `holdout` was not read.

With the fine-tuned OSNet, cutoffs 0.4, 0.25 and 0.1 gave average `tune` IDF1 56.2, 56.1 and 55.8
(0.62: 56.2), so the cutoff makes no useful difference.

**Team detectors.** Everything above used RF-DETR Small and YOLOX-S. The five re-ID models were then
run, at the default cutoff 0.62, on the team's detectors: FishTrack23 (baseline v2) and the team's two
held-out competition chunks (baseline v3, thresholds 0.65). Run from the repository root; `CONTROL=1`
reruns without re-ID, which must differ by zero (it did, on both data sets):

    S=/home/ansonl32/koa_scratch
    M=$S/reid_models
    control=1
    for m in $M/osnet_x0_25_msmt17.pt hf-hub:BVRA/MegaDescriptor-T-224 \
             hf-hub:BVRA/MegaDescriptor-L-224 $M/osnet_x0_25_fish.pt $M/megadescriptor_t_fish.pt; do
      sbatch --export=ALL,REID_MODEL=$m,CONTROL=$control,BASE=$S/runs/baseline-v2-seed0_heldout,DETS=$S/runs/ft23-validate-x,DETECTORS="rfdetr_l_base rfdetr_l_comp yolo26x_seed0_heldout" scripts/reid_e0.slurm
      sbatch --export=ALL,REID_MODEL=$m,CONTROL=$control,NAME=comp-heldout scripts/reid_e0.slurm
      control=0
    done

MegaDescriptor-L on FishTrack23 needs more than the script's 12 hours (it timed out once): add
`--time=36:00:00` to that `sbatch`. Reports are
`runs/compare/botsort-reid-<model>-<data>-<baseline>/reid/comparison.md`.

**Result, FishTrack23 `holdout`** (160 chunks, 17 recordings), pooled IDF1 with BoT-SORT; the oracle
is 99.99 for all rows:

| | RF-DETR-L base | RF-DETR-L comp | YOLO26-X |
|---|---|---|---|
| no re-ID (motion only) | 58.40 | 59.73 | 21.79 |
| OSNet x0.25, pretrained | 55.57 (-2.83, worse) | 51.84 (-7.88, worse) | 21.28 (-0.52, no clear difference) |
| MegaDescriptor-T, pretrained | 55.51 (-2.88, worse) | 52.06 (-7.67, worse) | 21.19 (-0.60, no clear difference) |
| MegaDescriptor-L, pretrained | 55.59 (-2.81, worse) | 52.09 (-7.64, worse) | 21.11 (-0.68, no clear difference) |
| OSNet x0.25, fish-trained | 55.75 (-2.65, worse) | 51.93 (-7.80, worse) | 21.27 (-0.52, no clear difference) |
| MegaDescriptor-T, fish-trained | 55.78 (-2.62, worse) | 52.01 (-7.72, worse) | 21.13 (-0.66, no clear difference) |

Re-ID is not adopted: on both RF-DETR-L models all five models are worse with the 95% interval below
zero, by 2.6 to 2.9 (base) and 7.6 to 7.9 (comp) IDF1 points, and ID switches rise by 27 to 59. On
YOLO26-X, which is weak on FishTrack23, the difference includes zero. The fish-trained models are
about 0.1 to 0.3 better than the pretrained ones, within noise. The `tune` half agrees (motion only
65.1, 62.7 and 22.9; every model 56 to 58, 56 and 20.4 to 20.7). The control reports differ by zero.

**Result, team chunks 0306 and 0507** (two chunks, so no verdict): all five models give
the same numbers: RF-DETR-L base 72.33 (unchanged), RF-DETR-L comp 64.71 against 64.30, YOLO26-X
98.32 against 98.01, oracle 99.55 against 99.40, ID switches unchanged. Identical results from
different models suggest a few boxes changed hands for a reason that does not depend on how well the
model matches fish. Too few chunks to say more.

Caveats: the RF-DETR-L training videos are unverified; YOLO26-X was trained on competition data and
is weak on FishTrack23.

To try another tracker on detections that already exist, skip detection:

    STAGES="track score report" TRACKERS="boxmot:ocsort" \
      sbatch src/trackan/track/run_tracking_test.slurm $SCRATCH/runs/compare   # same OUT_DIR

### The report

The last stage runs `trackan-report OUT_DIR`, which writes `report.md`, `detection.csv`,
`tracking.csv`, `per_sequence.csv` and (with `--plots`) two charts. Every tracking metric
TrackEval computes is in the JSON files and the report: HOTA family (HOTA, DetA, AssA, DetRe,
DetPr, AssRe, AssPr, LocA), CLEAR (MOTA, MOTP, MODA, sMOTA, MT/PT/ML, Frag, IDSW, TP/FP/FN),
Identity (IDF1, IDP, IDR) and the counts. The best value in each column is bold; the oracle
row (ground-truth boxes) is a reference. `--bootstrap N` adds 95% intervals over chunks,
which matters when only a few sequences are scored.

### The Competition_Dataset

`$ROOT/manifest.json` lists `train`, `validate` and `extra` chunks (the `extra` ones are the
detection/tracking supplement). Many chunks have no `annotations.json`; the evaluation
commands skip those by default (`--missing-annotations skip`; `empty` reads them as "no fish",
`error` fails). Chunks with fewer than 2 frames or no boxes are left out of the tracking
scores (`--min-frames`) but stay in the detection score. List what loads:

    uv run python -m trackan.data.release $ROOT --no-check

Run the detectors on the labeled validation chunks, then on the supplement (detection score
is the useful one there, because its chunks are short):

    RELEASE_ROOT=$ROOT SPLIT=validate DETECTORS="yolox rfdetr" \
      sbatch --export=ALL src/trackan/track/run_tracking_test.slurm $SCRATCH/runs/competition-validate
    RELEASE_ROOT=$ROOT SPLIT=extra DETECTORS="yolox rfdetr" \
      sbatch --export=ALL src/trackan/track/run_tracking_test.slurm $SCRATCH/runs/competition-extra

Do not tune the confidence cut-off or tracker thresholds on the split you report.

What the real package looks like (checked on Koa):

- The manifest points the `extra` chunks at `extra/<chunk>`, but the supplement ships as
  `detection_tracking supplement/public/<chunk>`. Link it once so the manifest paths resolve:

      cd "$ROOT" && ln -s "detection_tracking supplement/public" extra

- Only about half of each chunk's frames have an image file, although the labels cover all
  of them (for example 45 of 89 images in `train/0302`). `--missing-images skip` (the default
  in the evaluation tools) drops the frames without an image and renumbers the rest 1..N,
  identically in `write_detections`, `run_tracker` and both scorers; `error` fails instead.
  The kept frames are not evenly spaced in time, so trackers see gaps of one or more frames.
- 5 of 9 `train` and 4 of 8 `validate` chunks have no `annotations.json` while the manifest
  lists fish for them, so they are unlabeled (not empty) and are skipped. About 71 validation
  frames in 4 chunks are labeled with an image, so tracking scores there are very noisy and
  detection scores on the supplement are the more reliable number.

### Drawing ground truth next to tracks

`trackan.track.visualize` draws one chunk for one detector and tracker: ground truth on the left,
the tracker's boxes on the right, each box coloured and labelled by its track id (the right side
also shows the confidence). It reads an evaluation run's `OUT_DIR/<detector>/tracks/<tracker>/`
and the release the run used, needs no GPU, and loads only the chosen chunk.

    # which chunks have tracks (frames, ground-truth and predicted box counts)
    $PY -m trackan.track.visualize $SCRATCH/runs/comp-validate-e10 --release-root $ROOT \
      --split validate --detector rfdetr --tracker boxmot:bytetrack --list
    # draw one chunk
    $PY -m trackan.track.visualize $SCRATCH/runs/comp-validate-e10 --release-root $ROOT \
      --split validate --detector rfdetr --tracker boxmot:bytetrack --chunk <id>

It writes `frame_0001.png`, ... and `<chunk>.mp4` (when OpenCV is installed) to
`OUT_DIR/viz/<detector>_<tracker>_<chunk>/`. Options: `--frames 1-50`, `--max-width` (default
1920, 0 keeps full size), `--fps` (default 10), `--no-video`, `--out DIR`. Ground-truth and
predicted ids are numbered independently; look for one fish keeping one id over time.

## Where things are on Koa

All under `$SCRATCH` = `/home/ansonl32/koa_scratch`.

| What | Path |
|---|---|
| FishTrack23 evaluation data | `fishtrack23_clean/data/shard_4` (split `validate`) |
| FishTrack23 training layouts | `fishtrack23_coco`, `fishtrack23_rfdetr` |
| Competition data | `Competition_Dataset` (`extra` links to `detection_tracking supplement/public`) |
| YOLOX-S weights | `YOLOX_outputs/yolox_s-fishtrack23/best_ckpt.pth` |
| RF-DETR Small weights (baseline v1) | `RFDETR_outputs/rfdetr_small-fishtrack23-e10/checkpoint_best_total.pth` |
| YOLO26-X weights (folder says L) | `YOLO26_L/seed<0-2>/<heldout, fold0-2>/last.pt` |
| RF-DETR-L weights (folder says X) | `RFDETR_X/base_last.ckpt`, `RFDETR_X/comp_last.ckpt` |
| Re-ID weights | `reid_models/osnet_x0_25_msmt17.pt` |
| Detections and results | `runs/`: `*-e10` (v1 detections), `ft23-validate-x`, `baseline-v1`, `baseline-v2-*`, `errors/`, `compare/` |
| Environments | `fishtrack23-env` (v1, tracking, scoring), `detx-env` (YOLO26-X, RF-DETR-L) |

Only the YOLO26-X and RF-DETR-L folders have been confirmed on Koa; the rest come from the
scripts and earlier runs. To check them:

    cd $SCRATCH && ls -d fishtrack23_clean/data/shard_4/validate fishtrack23_coco fishtrack23_rfdetr \
      Competition_Dataset/extra YOLOX_outputs/yolox_s-fishtrack23/best_ckpt.pth \
      RFDETR_outputs/rfdetr_small-fishtrack23-e10/checkpoint_best_total.pth YOLO26_L/seed*/*/last.pt \
      RFDETR_X/*.ckpt reid_models/* runs/* fishtrack23-env detx-env

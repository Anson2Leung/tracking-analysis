# YOLOX baseline detector (FishTrack23)

Optional. The tracking side ([`../README.md`](../README.md)) only needs det
files. This folder builds a one-class (`fish`) YOLOX detector on FishTrack23 so
trackers can be tested on realistic, imperfect detections: get the data,
prepare it, train, and write det files with the trained model.

| Step | What | File |
| --- | --- | --- |
| 1 | Get FishTrack23 (two routes) | `scripts/downloadfishtrack.py` **or** the Google Drive zips + `scripts/unzip_fishtrack23.py` |
| 2 | Put it in YOLOX's COCO layout | `convert_viame_dive.py` (route 1) **or** `prepare_drive_release.py` (route 2) |
| 3 | Train YOLOX-S | `train_yolox.slurm <step 2 output>` |
| 4 | Checkpoint to start from | `get_yolox_checkpoint.sh` |
| 5 | Write det files with the trained model | `python -m trackan.track.write_detections` (see below) |
| RF-DETR | Same data, RF-DETR Small instead of YOLOX-S | `prepare_rfdetr_dataset.py`, `train_rfdetr.slurm`, `smoke_rfdetr.slurm` (see [RF-DETR](#rf-detr)) |

Both data routes end in the same layout, so steps 3 and 5 do not depend on the route:

    <dataset>/
      train2017/...
      val2017/...
      annotations/
        instances_train2017.json
        instances_val2017.json

`example_exp_yolox_s.py` is a template experiment file; the experiment actually
used on Koa lives in the YOLOX checkout.

## Get FishTrack23

There are two routes. Pick one.

### Route 1: raw VIAME download (Dive CSVs)

Download the raw collection from VIAME with the Girder downloader. The
destination is always explicit:

    uv run --with girder-client python scripts/downloadfishtrack.py --out /path/to/FishTrack23
    sbatch scripts/download_viame.slurm /path/to/FishTrack23

Then convert it with `convert_viame_dive.py`; see [Convert the raw VIAME
download](#convert-the-raw-viame-download).

### Route 2: preprocessed release from Google Drive

The preprocessed FishTrack23 release is also published as zipped shards on
Google Drive, in the same layout as the CDC challenge release: chunks of 30 FPS
frames with an `annotations.json` per chunk and a `manifest.json` per shard.
There are four shards (`shard_1` ... `shard_4`); only `shard_4` has a
`validate` split. In total it is about 60 GiB unzipped, so check the free space
on the target disk first.

Each shard folder on Drive holds `fishtrack23_release_shard_N_partXX_of_YY.zip`
files (whole chunks, so each part unzips on its own), `SHA256SUMS_shard_N.txt`,
and a copy of the manifest.

**1. Download** the shard folders (including the `SHA256SUMS` files) from the
[FishTrack23 Drive folder](https://drive.google.com/drive/folders/1HBvsjNg27sFBreOZawulNmfdL0RXmte9)
to a directory, keeping each `shard_N/` folder.

**2. Unzip.** The source (the download directory) comes first; the destination
is `--out`:

    python scripts/unzip_fishtrack23.py /path/to/download --out /path/to/data

Every part is checked against `SHA256SUMS_shard_N.txt`, then all parts are
extracted into the same directory, giving the layout `trackan.data.release.load_release`
reads:

    data/
      shard_1/manifest.json
      shard_1/train/<chunk>/{images/, annotations.json}
      ...
      shard_4/validate/<chunk>/...

Options: `--shards 1 4` selects shards; `--skip-verify` skips the checksum
check. Reruns skip zips that are already extracted. Chunk ids restart in every
shard, so each `shard_N` is its own release root.

**3. Prepare** the YOLOX COCO tree (run from the repository root):

    uv run python -m trackan.track.baseline.prepare_drive_release /path/to/data \
      --out /home/ansonl32/koa_scratch/fishtrack23_coco

This writes `train2017/`, `val2017/` and `annotations/instances_{train,val}2017.json`
with the single class `fish`. Release `train` becomes `train2017` and `validate`
becomes `val2017`. Images are symlinked; `--copy` copies them instead. The
output directory must be new or empty.

| Option | Default | Meaning |
| --- | --- | --- |
| `DATA_ROOT` | Required | Directory holding the `shard_N` release roots. |
| `--out DIR` | Required | New or empty output directory. |
| `--copy` | Off | Copy images instead of symlinking them. |
| `--no-check` | Off | Skip release validation (the images are still opened once for their size). |
| `--cache-dir DIR` | `<out>.cache` | Where finished shard loads are cached. |
| `--no-cache` | Off | Do not read or write the cache. |

Notes:

- Loading and validating a shard is the slow step, and the script prints
  progress while it runs. Each finished shard is cached, so after an
  interruption you can delete `--out` (keep the cache) and rerun without
  reloading finished shards. Delete the cache directory to force a fresh load.
  The cache is keyed on each shard's `manifest.json`, so delete it if you
  replace images without changing the manifest.
- Chunk ids and image filenames restart in every shard, so images go into one
  subfolder per shard (`train2017/shard_N/<image>.jpg`, with `file_name` set to
  `shard_N/<image>.jpg`) and each shard's image ids are offset by `N * 10**8`
  so they stay unique.
- About 81% of boxes are interpolated between labeled frames
  (`"interpolated": true` in `annotations.json`). All boxes are included.
- This release has no test split, so no `test2017/` is written.

## Convert the raw VIAME download

This section applies to route 1 only. Use `convert_viame_dive.py` for the Dive
CSV layout. It is separate from `convert_coco.sh`, which converts this project's
manifest-based release data. The input root should contain `Train/` and `Test/`.
Each split contains per-recording folders with either an MP4 or numbered PNG
frames. The matching CSV can be directly in the recording folder or under
`auxiliary/`:

    FishTrack23/
      Train/
        VideoA/
          VideoA.mp4
          auxiliary/VideoA.csv
      Test/
        VideoB/
          frame000001.png
          frame000002.png
          auxiliary/VideoB.csv

If matching CSV copies exist in both locations, the converter uses the one
under `auxiliary/` and treats the direct copy as a duplicate.

When both an MP4 and a numbered PNG sequence exist in one folder, the converter
uses the MP4. For image sequences, each distinct frame group in CSV row order
maps 1-indexed to `frameNNNNNN.png`: the 44th group uses `frame000044.png`.
Multiple CSV rows with the same frame identifier are grouped as annotations
for that one image. Image-sequence selection uses this row order rather than
timestamps, so image-only CSVs do not need FPS metadata. The converter checks
that the numbered sequence is exactly `1..N` for the `N` CSV frame groups.
Image-sequence directories without a CSV under `auxiliary/` are ignored; loose
CSV files directly under `Train/` or `Test/` are ignored as well. A top-level
directory named `Video <recording>.mp4/` is treated as a duplicate wrapper only
when its sibling `<recording>/` folder has an annotation CSV. If the sibling
already has media, the wrapper is skipped; if it has only the CSV, media from
the wrapper is paired with that CSV. CSV copies inside `.ipynb_checkpoints/` are
ignored.

Run the converter through `uv` so it can provide OpenCV (`cv2`) without
installing it into the YOLOX training environment:

    uv run --no-project --with opencv-python-headless \
      python src/trackan/track/baseline/convert_viame_dive.py /path/to/FishTrack23 \
      --out /mnt/lustre/koa/scratch/<user_name>/fishtrack23_yolox

The script writes only frames that have CSV annotations. For MP4s it seeks by
the CSV timestamp; for image sequences it reads the corresponding PNG directly.
It converts top-left/bottom-right boxes to COCO `x, y, width, height` and
assigns every box to the single `fish` class. Track IDs and species labels are
not used as detector classes.

The output also contains `test2017/` and `instances_test2017.json`. When there
is no validation directory, 20% of the `Train/` recording folders are assigned
to validation by default. Splitting is deterministic (seed `42`) and keeps all
frames from a recording together. If `Val/`, `Valid/`, or `Validation/` exists,
that split is used instead. `Test/` remains held out from training. The output
directory must be empty; the script stops rather than overwrite existing files.
It requires at least two training recording folders to create a recording-level
train/validation split.

| Option | Default | Meaning |
| --- | --- | --- |
| `INPUT_ROOT` | Required | Parent directory containing `Train/` and `Test/`. |
| `--out DIR` | Required | New or empty directory for the extracted images and COCO annotations. |
| `--val-fraction VALUE` | `0.2` | Fraction of training recording folders held out for validation when no validation folder exists. Must be greater than 0 and less than 1. |
| `--seed N` | `42` | Seed used to choose validation recording folders reproducibly. |

On Koa, `convert_viame_dive.slurm` runs this conversion as its own job:

    sbatch src/trackan/track/baseline/convert_viame_dive.slurm /path/to/FishTrack23 /home/ansonl32/koa_scratch/fishtrack23_coco

Submit from the repository root: the job locates the converter under the
directory where `sbatch` is run, because SLURM stages the job script under
`/var/spool`. Conversion requests 4 CPUs, 32 GB of memory and up to 3 days, and
writes `fishtrack23-convert-JOBID.out` and `.err` in the submission directory.
To give conversion a dependency on an earlier job, use its `--submit` mode
(it sets `afterany`); replace the final number with the job ID printed by
`sbatch`, or omit it to submit immediately:

    bash src/trackan/track/baseline/convert_viame_dive.slurm --submit /path/to/FishTrack23 /home/ansonl32/koa_scratch/fishtrack23_coco 12345678

The first conversion `uv run --with opencv-python-headless` may need
package-index access to download OpenCV. If Koa compute nodes cannot reach
package indexes, resolve and cache it once from the repository root on a
machine with network access:

    uv run --no-project --with opencv-python-headless python -c \
      'import cv2; print(cv2.__version__)'

## Train on Koa

`train_yolox.slurm` trains YOLOX-S on the dataset from either route in a
single-GPU job. You pass only the dataset directory; the other Koa paths are
fixed inside the script:

- YOLOX checkout (Megvii): `/home/ansonl32/YOLOX`
- Custom EXP: `/home/ansonl32/YOLOX/exps/example/custom/yolox_s-fishtrack23.py`
- COCO pretrained checkpoint: `/home/ansonl32/koa_scratch/YOLOX/yolox_s.pth`
- Example dataset: `/home/ansonl32/koa_scratch/fishtrack23_coco`
- Training outputs: `/home/ansonl32/koa_scratch/YOLOX_outputs`

The EXP file is not part of this repository. The job overrides `data_dir` with
the dataset directory you pass and `num_classes` with 1 on the training command
line, so those two do not have to match the EXP. The EXP still has to set the
annotation names (and should set them to these values if you run it by hand):

    self.data_dir = "/home/ansonl32/koa_scratch/fishtrack23_coco"
    self.train_ann = "instances_train2017.json"
    self.val_ann = "instances_val2017.json"
    self.num_classes = 1

Submit training once the dataset exists:

    sbatch src/trackan/track/baseline/train_yolox.slurm /home/ansonl32/koa_scratch/fishtrack23_coco

To make training wait for an earlier job (for example a conversion) to succeed,
use `--submit` with that job's ID, which sbatch printed. The helper adds
`--dependency=afterok:<job-id>`; it cannot look the ID up itself:

    bash src/trackan/track/baseline/train_yolox.slurm --submit /home/ansonl32/koa_scratch/fishtrack23_coco 12345678

Training requests one GPU from Koa's `gpu` partition, 10 CPUs, 64 GB of memory
and up to 3 days, and writes `train-yolox-fish23-JOBID.out` and `.err` in the
submission directory. Change `BATCH_SIZE` (default 8) at submission if needed:

    sbatch --export=ALL,BATCH_SIZE=4 \
      src/trackan/track/baseline/train_yolox.slurm /home/ansonl32/koa_scratch/fishtrack23_coco

To continue a run that stopped (for example after an error at evaluation), point
`RESUME_CKPT` at its last checkpoint. YOLOX saves `latest_ckpt.pth` at the end of
every epoch, before it evaluates, and resumes from the epoch after it:

    sbatch --export=ALL,PYTHON_BIN=/home/ansonl32/koa_scratch/fishtrack23-env/bin/python,RESUME_CKPT=/home/ansonl32/koa_scratch/YOLOX_outputs/yolox_s-fishtrack23/latest_ckpt.pth \
      src/trackan/track/baseline/train_yolox.slurm /home/ansonl32/koa_scratch/fishtrack23_coco

The `gpu` partition permits up to 3 days; the 4-hour `gpu-sandbox` partition is
for short GPU work. Runtime depends on the number of frames and the filesystem,
so the maximum time request is a starting point, not an estimate. See [Koa
partition information] and [Koa GPU request instructions] for current policy.

### Python environment

A Python environment is the interpreter plus the packages installed with it.
Training needs PyTorch with CUDA support and the YOLOX Python package;
`YOLOX_REPO` in the script supplies the YOLOX source checkout. Point
`PYTHON_BIN` to the Python that has PyTorch and YOLOX installed. To create it
from the CDC repository root on Koa (`uv sync` creates the environment if it
does not exist):

    export UV_PROJECT_ENVIRONMENT=/home/ansonl32/koa_scratch/fishtrack23-env
    uv sync --extra detect

The `detect` extra includes PyTorch and the packages the YOLOX training script
imports that PyTorch/Ultralytics do not already bring (`loguru`, `tabulate`,
`tensorboard`) and `ninja`. YOLOX compiles a small C++ extension (fast COCO
evaluation) the first time it evaluates, at the end of the first epoch, so the
job also needs `ninja` on `PATH` and a C++ compiler (`c++`/`g++`; on Koa load a
compiler module, or set `CXX`). The job puts the environment's `bin` directory
on `PATH` and checks both before training starts.
If training still stops with a `ModuleNotFoundError` for another package from
the YOLOX checkout's `requirements.txt`, add it to the `detect` extra in
`pyproject.toml` and rerun `uv sync --extra detect`.

Check the PyTorch and YOLOX imports with:

    PYTHONPATH="/home/ansonl32/YOLOX${PYTHONPATH:+:$PYTHONPATH}" \
      uv run python -c \
      'import torch, yolox; print(torch.__version__); print("CUDA:", torch.cuda.is_available()); print(yolox.__file__)'

On the login node, `CUDA: False` can be expected; the batch job checks CUDA
after Slurm allocates its GPU. Then submit with that interpreter:

    sbatch --export=ALL,PYTHON_BIN=/home/ansonl32/koa_scratch/fishtrack23-env/bin/python \
      src/trackan/track/baseline/train_yolox.slurm /home/ansonl32/koa_scratch/fishtrack23_coco

If your training Python is already `python3`, the plain `sbatch` command works.
The script checks PyTorch, YOLOX, GPU access and that the dataset is present.
Find an interpreter path in an interactive shell with `which python`.

## Download a YOLOX checkpoint

The training script expects the COCO-pretrained `yolox_s.pth` at the path above.
Download it from the repository root:

    bash src/trackan/track/baseline/get_yolox_checkpoint.sh

This downloads `yolox_s` by default into the current working directory; direct
it to KOA scratch with `--out-dir`. The script requires `curl` and network
access, and creates missing directories with `mkdir -p`:

    SCRATCH_DIR="/mnt/lustre/koa/scratch/${USER:-$(id -un)}"
    bash src/trackan/track/baseline/get_yolox_checkpoint.sh yolox_s --out-dir "$SCRATCH_DIR"

| Option | Default | Meaning |
| --- | --- | --- |
| `MODEL` | `yolox_s` | Official variant: `yolox_s`, `yolox_m`, `yolox_l`, `yolox_x`, or `yolox_darknet`. Provide it as the first argument. |
| `--url URL` | Official URL for `MODEL` | Download a checkpoint from a custom URL instead. The URL must end in a filename. |
| `--out-dir DIR` | Current working directory | Save the checkpoint in this directory. Missing directories are created. |
| `--force` | Off | Replace a checkpoint file that already exists at the destination. |
| `--help` | — | Show the script's usage. |

The official model-zoo checkpoints are generic pretrained weights, not
fish-trained. For tracking fish, use the fish-trained checkpoint produced by
training above, with its matching experiment file.

## Write det files with the trained model

Run `trackan.track.write_detections` in the **training environment** (a GPU node)
with the Megvii YOLOX checkout on `PYTHONPATH`. It applies YOLOX's own
evaluation preprocessing, so the detector sees the same inputs as at training
time, and it imports no tracker. YOLOX writes the best checkpoint to
`<output_dir>/<exp_name>/best_ckpt.pth`.

    PYTHONPATH=/home/ansonl32/YOLOX \
      /home/ansonl32/koa_scratch/fishtrack23-env/bin/python -m trackan.track.write_detections \
      --release-root /home/ansonl32/koa_scratch/fishtrack23_clean/data/shard_4 \
      --split validate --out /home/ansonl32/koa_scratch/runs/dets \
      --exp-file /home/ansonl32/YOLOX/exps/example/custom/yolox_s-fishtrack23.py \
      --checkpoint /home/ansonl32/koa_scratch/YOLOX_outputs/yolox_s-fishtrack23/best_ckpt.pth \
      --device cuda:0

Then track and score the det files as described in the
[tracking guide](../README.md#end-to-end-with-the-baseline-detector-on-koa). The
whole check/oracle/detect/track/score sequence also runs as one Slurm job with
[`run_tracking_test.slurm`](../README.md#run-the-whole-test-on-koa-with-one-script).

[Koa partition information]: https://uhawaii.atlassian.net/wiki/spaces/HPC/pages/430407770/The+Basics+Partition+Information+on+Koa
[Koa GPU request instructions]: https://uhawaii.atlassian.net/wiki/spaces/HPC/pages/430407800/How+to+Request+GPUs+on+Koa

## RF-DETR

RF-DETR trains on the same FishTrack23 data as YOLOX-S, so the two detectors can be compared
(see the comparison in [`../README.md`](../README.md)). It needs the training environment
(`uv sync --extra detect`) and a GPU.

**1. Convert** the YOLOX COCO tree (the output of step 2 above) to RF-DETR's `train/` and
`valid/` layout. Images are symlinked, not copied; `--copy` copies them:

    uv run python -m trackan.track.baseline.prepare_rfdetr_dataset /path/to/fishtrack23_coco       --out /path/to/fishtrack23_rfdetr

**2. Train** RF-DETR Small (same options style as `train_yolox.slurm`):

    sbatch src/trackan/track/baseline/train_rfdetr.slurm /path/to/fishtrack23_rfdetr
    bash src/trackan/track/baseline/train_rfdetr.slurm --submit /path/to/fishtrack23_rfdetr 12345678

Settings are environment variables: `SIZE` (nano, small, medium, base), `EPOCHS`, `BATCH_SIZE`,
`GRAD_ACCUM`, `LR`, `OUT_DIR`, `PRETRAIN`, `RESUME_CKPT`, `TRAIN_ARGS`; pass them with
`sbatch --export=ALL,EPOCHS=50,...`. The default effective batch is 8 x 2 = 16. The best
weights are `$OUT_DIR/checkpoint_best_total.pth`.

**3. Write det files** with the trained model (the confidence floor defaults to 0.05; RF-DETR
has no NMS, so its scores are not on the same scale as YOLOX's):

    uv run python -m trackan.track.write_detections --release-root data/shard_4 --split validate       --out runs/rfdetr/dets --detector rfdetr --checkpoint /path/to/checkpoint_best_total.pth       --device cuda:0

### Smoke run

`smoke_rfdetr.slurm` runs the whole RF-DETR path on a small subset in under an hour
(convert ~400 images, train 1 epoch, detect 3 validate chunks, detection score, track,
tracking score). Its numbers mean nothing; it checks that every stage runs:

    sbatch src/trackan/track/baseline/smoke_rfdetr.slurm /path/to/fishtrack23_coco

### Detection score

The detection metric is `SD`, the mean F1 over eight IoU thresholds (not average precision):

    uv run python -m trackan.score.detect --release-root data/shard_4 --split validate       --detections runs/rfdetr/dets --conf 0.5 --sweep-conf

See the docstring of `trackan/score/detect.py` for the exact matching rules. The eight
thresholds default to 0.50, 0.55, ..., 0.85 and are set with `--thresholds`. Training itself
selects checkpoints with each framework's own validation metric (COCO AP), not SD.

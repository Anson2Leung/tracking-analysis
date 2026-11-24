"""Train an RF-DETR detector on the one-class (``fish``) FishTrack23 data.

The counterpart of ``train_yolox.slurm`` for RF-DETR (the ``rfdetr`` package). The dataset
is the tree ``prepare_rfdetr_dataset`` writes (``train/`` and ``valid/``, each with
``_annotations.coco.json``). Submit it on a GPU node with ``train_rfdetr.slurm``, or run::

    uv run python -m trackan.track.baseline.train_rfdetr /path/to/fishtrack23_rfdetr \\
      --output-dir runs/rfdetr_small-fishtrack23 --size small --epochs 100 --batch-size 8

The best checkpoint is ``<output-dir>/checkpoint_best_total.pth`` (EMA or regular weights,
whichever validated better); pass it to ``write_detections --detector rfdetr --checkpoint``.
The settings used are saved to ``<output-dir>/train_config.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

SIZES = ("nano", "small", "medium", "base")
MODEL_CLASSES = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "base": "RFDETRBase",
}


def build_train_kwargs(args: argparse.Namespace) -> dict:
    """Keyword arguments for ``RFDETR.train`` from the command line."""
    kwargs: dict = {
        "dataset_dir": str(Path(args.dataset_dir).resolve()),
        "output_dir": str(Path(args.output_dir).resolve()),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "num_workers": args.num_workers,
    }
    if args.lr is not None:
        kwargs["lr"] = args.lr
    if args.seed is not None:
        kwargs["seed"] = args.seed
    if args.device:
        kwargs["device"] = args.device
    if args.resume:
        kwargs["resume"] = str(Path(args.resume).resolve())
    return kwargs


def check_dataset(dataset_dir: Path) -> None:
    """Fail early, with the fix, when the dataset is not in RF-DETR's layout."""
    for split in ("train", "valid"):
        ann = dataset_dir / split / "_annotations.coco.json"
        if not ann.is_file():
            raise FileNotFoundError(
                f"{ann} not found; build it with "
                "python -m trackan.track.baseline.prepare_rfdetr_dataset"
            )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset_dir", help="RF-DETR dataset root (train/, valid/)")
    parser.add_argument("--output-dir", required=True, help="where checkpoints and logs go")
    parser.add_argument("--size", choices=SIZES, default="small", help="model size (default small)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, help="learning rate (default: the model's)")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", help="torch device, for example cuda:0 (default: auto)")
    parser.add_argument(
        "--pretrain-weights",
        help="starting checkpoint (default: the official COCO weights, downloaded on first use)",
    )
    parser.add_argument("--resume", help="continue from this checkpoint (last.ckpt or .pth)")
    args = parser.parse_args(argv)

    try:
        check_dataset(Path(args.dataset_dir))
    except FileNotFoundError as exc:
        sys.exit(f"error: {exc}")
    try:
        import rfdetr
    except ImportError as exc:
        sys.exit(f"error: rfdetr is not importable ({exc}); run `uv sync --extra detect`")

    model_kwargs = {"pretrain_weights": args.pretrain_weights} if args.pretrain_weights else {}
    model = getattr(rfdetr, MODEL_CLASSES[args.size])(**model_kwargs)
    train_kwargs = build_train_kwargs(args)
    out = Path(train_kwargs["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    config = {"size": args.size, "pretrain_weights": args.pretrain_weights, **train_kwargs}
    (out / "train_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"training RF-DETR {args.size}: {config}", flush=True)
    model.train(**train_kwargs)
    print(f"done; best checkpoint: {out / 'checkpoint_best_total.pth'}")


if __name__ == "__main__":
    main()

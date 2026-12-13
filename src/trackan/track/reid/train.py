"""Fine-tune a re-ID backbone on fish crops made by ``trackan.track.reid.crops``.

The loss is a batch-hard triplet loss. A chunk's identities are not linked to those of other
chunks, so a crop from another chunk of the same recording may show the same fish: such pairs are
never used as negatives, and there is no identity-classification loss.

Checkpoints are chosen by mAP on the held-out training recordings, searching among the crops of the
query's own chunk (what a tracker has to tell apart). The starting weights are scored the same way.
FishTrack23 validation is not read here.

    python -m trackan.track.reid.train --crops $SCRATCH/reid_crops --model osnet \\
      --weights $SCRATCH/reid_models/osnet_x0_25_msmt17.pt \\
      --out $SCRATCH/reid_models/osnet_x0_25_fish.pt
    python -m trackan.track.reid.train --crops $SCRATCH/reid_crops --model megadescriptor-t \\
      --out $SCRATCH/reid_models/megadescriptor_t_fish.pt

MegaDescriptor is CC BY-NC 4.0 (Čermák et al., WACV 2024); weights fine-tuned from it keep that
license. Needs ``torch``, ``timm`` and, for OSNet, ``boxmot``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from trackan.track import reid_timm

MEGADESCRIPTOR = "hf-hub:BVRA/MegaDescriptor-T-224"
MEGADESCRIPTOR_ARCH = "swin_tiny_patch4_window7_224"


@dataclass
class Backbone:
    """A network, how its crops are prepared and how it is saved."""

    net: torch.nn.Module
    size: tuple[int, int]
    mean: tuple | float
    std: tuple | float
    lr: float
    saved: dict
    antialias: bool = True

    def embed(self, batch: torch.Tensor) -> torch.Tensor:
        if self.saved.get("model_name") == "osnet_x0_25":
            # in training mode OSNet's forward returns class scores, so take the features
            net = self.net
            features = net.fc(net.global_avgpool(net.forward_features(batch)).flatten(1))
        else:
            features = self.net(batch)
        return F.normalize(features.float(), dim=1)


def osnet(weights: Path) -> Backbone:
    """OSNet x0.25 from boxmot, prepared as boxmot prepares it (256x128, ImageNet statistics)."""
    from boxmot.reid.core.registry import ReIDModelRegistry

    net = ReIDModelRegistry.build_model(
        "osnet_x0_25", weights, num_classes=1, pretrained=False, use_gpu=False
    )
    ReIDModelRegistry.load_pretrained_weights(net, weights)
    return Backbone(
        net,
        (256, 128),
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
        3e-4,
        {"model_name": "osnet_x0_25"},
        antialias=False,  # boxmot resizes without it
    )


def megadescriptor(weights: str) -> Backbone:
    return Backbone(
        reid_timm.load_model(weights),
        (reid_timm.SIZE, reid_timm.SIZE),
        reid_timm.MEAN,
        reid_timm.STD,
        1e-5,
        {"timm_arch": MEGADESCRIPTOR_ARCH, "license": "CC BY-NC 4.0"},
    )


def read_index(crops: Path) -> dict[str, list[dict]]:
    """``{part: rows}`` of ``index.csv``."""
    parts = defaultdict(list)
    with open(crops / "index.csv", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            parts[row["part"]].append(row)
    return parts


class Crops(torch.utils.data.Dataset):
    def __init__(self, root: Path, rows: list[dict], model: Backbone, augment: bool):
        self.root, self.rows, self.augment = root, rows, augment
        # workers get the preparation settings only, not the network (which may be on the GPU)
        self.prepare = (model.size, model.mean, model.std, model.antialias)
        self.identity = self._codes("identity")
        self.chunk = self._codes("chunk")
        self.recording = self._codes("recording")

    def _codes(self, key: str) -> list[int]:
        codes: dict[str, int] = {}
        return [codes.setdefault(row[key], len(codes)) for row in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        with Image.open(self.root / self.rows[i]["path"]) as image:
            pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
        if self.augment:
            if random.random() < 0.5:
                pixels = pixels.flip(2)
            gain = random.uniform(0.8, 1.2)
            pixels = (pixels.float() * gain).clamp(0, 255).to(torch.uint8)
        batch = reid_timm.preprocess([pixels], *self.prepare)
        return batch[0], self.identity[i], self.chunk[i], self.recording[i]


class IdentityBatches(torch.utils.data.Sampler):
    """Batches of ``p`` identities with ``k`` crops each.

    Identities are drawn chunk by chunk, up to ``per_chunk`` at a time, so that a batch holds fish
    seen together: those are certainly different and are the hard negatives.
    """

    def __init__(self, data: Crops, p: int = 32, k: int = 4, per_chunk: int = 4, seed: int = 0):
        self.p, self.k, self.per_chunk = p, k, per_chunk
        self.rows: dict[int, list[int]] = defaultdict(list)
        self.chunks: dict[int, set[int]] = defaultdict(set)
        for i, (identity, chunk) in enumerate(zip(data.identity, data.chunk, strict=True)):
            self.rows[identity].append(i)
            self.chunks[chunk].add(identity)
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return max(1, len(self.rows) // self.p)

    def __iter__(self):
        queue: list[int] = []
        for _ in range(len(self)):
            chosen: dict[int, None] = {}
            while len(chosen) < min(self.p, len(self.rows)):
                if not queue:
                    queue = list(self.chunks)
                    self.rng.shuffle(queue)
                group = sorted(self.chunks[queue.pop()])
                self.rng.shuffle(group)
                for identity in group[: min(self.per_chunk, self.p - len(chosen))]:
                    chosen[identity] = None
            batch = []
            for identity in chosen:
                rows = self.rows[identity]
                if len(rows) >= self.k:
                    batch += self.rng.sample(rows, self.k)
                else:
                    batch += self.rng.choices(rows, k=self.k)
            yield batch


def pair_masks(identity: torch.Tensor, chunk: torch.Tensor, recording: torch.Tensor):
    """``(positive, negative)`` pair masks of a batch.

    A negative is another identity from the same chunk or from another recording.
    """
    same = identity[:, None] == identity[None]
    certain = (chunk[:, None] == chunk[None]) | (recording[:, None] != recording[None])
    positive = same & ~torch.eye(len(identity), dtype=torch.bool, device=identity.device)
    return positive, ~same & certain


def triplet_loss(embeddings, identity, chunk, recording) -> torch.Tensor:
    """Soft-margin batch-hard triplet loss over the anchors that have both kinds of pair."""
    positive, negative = pair_masks(identity, chunk, recording)
    distance = torch.cdist(embeddings, embeddings)
    hardest_positive = distance.masked_fill(~positive, -torch.inf).max(1).values
    hardest_negative = distance.masked_fill(~negative, torch.inf).min(1).values
    usable = positive.any(1) & negative.any(1)
    if not usable.any():
        return embeddings.sum() * 0.0
    return F.softplus(hardest_positive[usable] - hardest_negative[usable]).mean()


def retrieval(embeddings: torch.Tensor, identity: list[int], chunk: list[int]) -> dict:
    """Rank-1 and mAP, the gallery being the other crops of the query's chunk.

    Chunks with a single identity cannot be got wrong and are left out.
    """
    groups = defaultdict(list)
    for i, c in enumerate(chunk):
        groups[c].append(i)
    hits, precisions = [], []
    labels = torch.tensor(identity)
    for rows in groups.values():
        if len(set(labels[rows].tolist())) < 2:
            continue
        similarity = embeddings[rows] @ embeddings[rows].T
        similarity.fill_diagonal_(-torch.inf)
        order = similarity.argsort(1, descending=True)[:, :-1]  # the query itself is last
        for q, ranked in zip(rows, order, strict=True):
            relevant = (labels[rows][ranked] == labels[q]).float()
            if not relevant.any():
                continue
            hits.append(float(relevant[0]))
            found = relevant.cumsum(0)
            ranks = torch.arange(1, len(relevant) + 1)
            precisions.append(float((found / ranks * relevant).sum() / relevant.sum()))
    if not hits:
        raise ValueError("no held-out chunk has two identities with two crops each")
    return {
        "queries": len(hits),
        "rank1": 100 * sum(hits) / len(hits),
        "mAP": 100 * sum(precisions) / len(precisions),
    }


@torch.inference_mode()
def evaluate(model: Backbone, data: Crops, device, batch_size: int, workers: int) -> dict:
    model.net.eval()
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, num_workers=workers)
    embeddings = torch.cat([model.embed(x.to(device)).cpu() for x, *_ in loader])
    return retrieval(embeddings, data.identity, data.chunk)


def save(model: Backbone, path: Path) -> None:
    state = {k: v.cpu() for k, v in model.net.state_dict().items()}
    torch.save({**model.saved, "state_dict": state}, path)


def train(
    model: Backbone,
    crops: Path,
    out: Path,
    epochs: int = 10,
    p: int = 32,
    k: int = 4,
    lr: float | None = None,
    device: str = "cpu",
    workers: int = 8,
    seed: int = 0,
) -> dict:
    """Train, keep the best epoch in ``out`` and return the scores of every epoch."""
    random.seed(seed)
    torch.manual_seed(seed)
    parts = read_index(crops)
    data = Crops(crops, parts["train"], model, augment=True)
    held = Crops(crops, parts["holdout"], model, augment=False)
    loader = torch.utils.data.DataLoader(
        data, batch_sampler=IdentityBatches(data, p, k, seed=seed), num_workers=workers
    )
    model.net.to(device)
    optimizer = torch.optim.AdamW(model.net.parameters(), lr=lr or model.lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * len(loader))
    amp = str(device).startswith("cuda")
    history = [{"epoch": 0, **evaluate(model, held, device, p * k, workers)}]
    print(f"starting weights: {history[0]}", flush=True)
    best = -1.0
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.net.train()
        losses = []
        for x, identity, chunk, recording in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                embeddings = model.embed(x.to(device))
            loss = triplet_loss(
                embeddings, identity.to(device), chunk.to(device), recording.to(device)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        scores = evaluate(model, held, device, p * k, workers)
        history.append({"epoch": epoch, "loss": sum(losses) / len(losses), **scores})
        print(history[-1], flush=True)
        if scores["mAP"] > best:
            best = scores["mAP"]
            save(model, out)
    report = {
        "crops": str(crops),
        "train_crops": len(data),
        "holdout_crops": len(held),
        "best_epoch": max(history[1:], key=lambda row: row["mAP"])["epoch"],
        "history": history,
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--crops", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=("osnet", "megadescriptor-t"))
    parser.add_argument("--weights", help="starting weights; required for osnet")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--p", type=int, default=32, help="identities per batch")
    parser.add_argument("--k", type=int, default=4, help="crops per identity")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.model == "osnet":
        if not args.weights:
            parser.error("--model osnet needs --weights osnet_x0_25_msmt17.pt")
        if "osnet_x0_25" not in args.out.name:
            parser.error("boxmot reads the model from the file name: keep osnet_x0_25 in --out")
        model = osnet(Path(args.weights))
    else:
        if "megadescriptor" not in args.out.name.lower():
            parser.error("keep megadescriptor in the --out file name, so the tracker can load it")
        model = megadescriptor(args.weights or MEGADESCRIPTOR)
    report = train(
        model,
        args.crops,
        args.out,
        args.epochs,
        args.p,
        args.k,
        args.lr,
        args.device,
        args.workers,
        args.seed,
    )
    print(json.dumps(report["history"], indent=2))


if __name__ == "__main__":
    main()

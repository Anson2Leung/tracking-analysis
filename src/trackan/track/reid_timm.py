"""MegaDescriptor (and other timm backbones) as a boxmot appearance encoder.

MegaDescriptor is by Čermák, Picek, Adam and Papafitsoros ("WildlifeDatasets: An open-source
toolkit for animal re-identification", WACV 2024), licensed CC BY-NC 4.0:
https://huggingface.co/BVRA/MegaDescriptor-L-224. Its backbone is the Swin Transformer.

Use it with ``--tracker-param reid_model=hf-hub:BVRA/MegaDescriptor-L-224`` (downloaded by timm
into the Hugging Face cache), or give the path of a checkpoint saved by
``trackan.track.reid.train``. Preprocessing follows the model card: 224x224, mean and std 0.5.
Needs ``torch`` and ``timm``.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

SIZE = 224
MEAN = STD = 0.5


def is_timm_model(model: str) -> bool:
    """Whether ``model`` names a model this module loads, rather than one boxmot knows."""
    return "megadescriptor" in model.lower()


def load_model(model: str) -> torch.nn.Module:
    """A headless backbone from a ``hf-hub:`` name or a ``trackan.track.reid.train`` checkpoint."""
    import timm

    if Path(model).is_file():
        saved = torch.load(model, map_location="cpu", weights_only=True)
        net = timm.create_model(saved["timm_arch"], pretrained=False, num_classes=0)
        net.load_state_dict(saved["state_dict"])
        return net
    if not model.startswith("hf-hub:"):
        raise ValueError(f"{model!r} is neither a file nor a hf-hub: name")
    return timm.create_model(model, pretrained=True, num_classes=0)


def crop_boxes(image: torch.Tensor, boxes: torch.Tensor) -> list[torch.Tensor]:
    """The pixels of each ``x1, y1, x2, y2`` box of a ``[3, H, W]`` image, at least 1 x 1."""
    height, width = image.shape[-2:]
    crops = []
    for x1, y1, x2, y2 in boxes.tolist():
        left = min(max(int(x1), 0), width - 1)
        top = min(max(int(y1), 0), height - 1)
        right = max(min(int(round(x2)), width), left + 1)
        bottom = max(min(int(round(y2)), height), top + 1)
        crops.append(image[:, top:bottom, left:right])
    return crops


def preprocess(
    crops: list[torch.Tensor], size=(SIZE, SIZE), mean=MEAN, std=STD, antialias: bool = True
) -> torch.Tensor:
    """``uint8`` RGB crops of any size to a normalized ``[N, 3, *size]`` batch."""
    batch = torch.cat(
        [
            F.interpolate(c[None].float(), size=size, mode="bilinear", antialias=antialias)
            for c in crops
        ]
    )
    mean = torch.as_tensor(mean, dtype=batch.dtype).reshape(-1, 1, 1)
    std = torch.as_tensor(std, dtype=batch.dtype).reshape(-1, 1, 1)
    return (batch / 255.0 - mean) / std


class TimmEncoder:
    """One L2-normalized embedding per detection: boxmot's ``AppearanceEncoder`` protocol."""

    def __init__(
        self,
        model: str | torch.nn.Module,
        device: str | None = None,
        batch_size: int = 32,
    ):
        net = load_model(model) if isinstance(model, str) else model
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.model = net.to(self.device).eval()
        self.batch_size = batch_size

    @property
    def embedding_dim(self) -> int:
        return int(self.model.num_features)

    @property
    def requirements(self):
        from boxmot.reid.protocols import EncoderRequirements

        return EncoderRequirements()

    @torch.inference_mode()
    def encode(self, frames, detections) -> list[torch.Tensor]:
        """One ``float32 [N, D]`` CPU tensor per frame, in the order of its detections."""
        out = []
        for frame, dets in zip(frames, detections, strict=True):
            crops = crop_boxes(frame.image, dets.geometry.values)
            features = [torch.zeros((0, self.embedding_dim))]
            for start in range(0, len(crops), self.batch_size):
                batch = preprocess(crops[start : start + self.batch_size]).to(self.device)
                features.append(F.normalize(self.model(batch).float(), dim=1).cpu())
            out.append(torch.cat(features))
        return out

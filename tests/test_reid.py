"""Re-ID crops, the timm encoder and the triplet training, on tiny synthetic data."""
# pylint: disable=missing-function-docstring

import csv
import json
import sys
import types

import pytest
from _reid_release import make_reid_release

from trackan.track.reid import crops


def test_crops_never_use_validate_or_excluded_recordings(tmp_path):
    root = make_reid_release(tmp_path / "shard_1")
    out = tmp_path / "crops"
    summary = crops.build([root], out, excluded={"rec03"}, stride=5, holdout=0.3)
    rows = list(csv.DictReader(open(out / "index.csv", encoding="utf-8")))
    # train recordings 01, 02 and 03; 03 is excluded; 04 is validate
    assert {r["recording"] for r in rows} == {"rec01", "rec02"}
    assert summary["chunks_left_out_as_validate_recordings"] == 1
    assert {r["part"] for r in rows} == {"train", "holdout"}
    assert all((out / r["path"]).is_file() for r in rows)
    held = {r["recording"] for r in rows if r["part"] == "holdout"}
    assert held.isdisjoint({r["recording"] for r in rows if r["part"] == "train"})


def test_sampled_crops_are_spaced_capped_and_paired(tmp_path):
    root = make_reid_release(tmp_path / "shard_1")
    chunk = crops.load_release(root, split="train", check=False)[0]
    picked = crops.sample_boxes(chunk, stride=5, max_per_track=2, min_size=1)
    assert picked and all(len(kept) == 2 for kept in picked.values())
    for kept in picked.values():
        assert kept[1][0].number - kept[0][0].number >= 5
    assert crops.sample_boxes(chunk, stride=100, max_per_track=8, min_size=1) == {}
    assert crops.sample_boxes(chunk, stride=1, max_per_track=8, min_size=1000) == {}


torch = pytest.importorskip("torch")


def test_preprocess_and_crop_boxes():
    from trackan.track import reid_timm

    image = torch.full((3, 40, 60), 255, dtype=torch.uint8)
    boxes = torch.tensor([[-5.0, -5.0, 10.0, 10.0], [70.0, 50.0, 80.0, 60.0]])
    cut = reid_timm.crop_boxes(image, boxes)
    assert [tuple(c.shape) for c in cut] == [(3, 10, 10), (3, 1, 1)]
    batch = reid_timm.preprocess(cut)
    assert tuple(batch.shape) == (2, 3, 224, 224)
    assert torch.allclose(batch, torch.ones_like(batch))  # (255/255 - 0.5) / 0.5


class _Net(torch.nn.Module):
    num_features = 4

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(3, 4)

    def forward(self, x):
        return self.head(x.mean((2, 3)))


def test_encoder_returns_one_normalized_row_per_box(monkeypatch):
    from trackan.track import reid_timm

    protocols = types.SimpleNamespace(EncoderRequirements=lambda: "none")
    monkeypatch.setitem(sys.modules, "boxmot.reid.protocols", protocols)
    encoder = reid_timm.TimmEncoder(_Net(), device="cpu", batch_size=2)
    frame = types.SimpleNamespace(image=torch.randint(0, 255, (3, 32, 32), dtype=torch.uint8))
    boxes = torch.tensor([[0.0, 0.0, 8.0, 8.0]] * 3)
    full = types.SimpleNamespace(geometry=types.SimpleNamespace(values=boxes))
    empty = types.SimpleNamespace(geometry=types.SimpleNamespace(values=boxes[:0]))
    out = encoder.encode([frame, frame], [full, empty])
    assert [tuple(t.shape) for t in out] == [(3, 4), (0, 4)]
    assert torch.allclose(out[0].norm(dim=1), torch.ones(3))
    assert encoder.embedding_dim == 4 and encoder.requirements == "none"


def test_adapter_sends_megadescriptor_to_the_timm_encoder(monkeypatch):
    from trackan.track import adapters, reid_timm

    monkeypatch.setattr(reid_timm, "TimmEncoder", lambda model, device=None: (model, device))
    adapters._reid_encoder.cache_clear()
    name = "hf-hub:BVRA/MegaDescriptor-T-224"
    assert adapters._reid_encoder(name, "cpu") == (name, "cpu")
    adapters._reid_encoder.cache_clear()


def test_negatives_skip_other_chunks_of_the_same_recording():
    from trackan.track.reid import train

    identity = torch.tensor([0, 0, 1, 2, 3])
    chunk = torch.tensor([0, 0, 0, 1, 2])
    recording = torch.tensor([0, 0, 0, 0, 1])
    positive, negative = train.pair_masks(identity, chunk, recording)
    assert positive[0].tolist() == [False, True, False, False, False]
    # same chunk: yes; other chunk of the same recording: no; other recording: yes
    assert negative[0].tolist() == [False, False, True, False, True]
    embeddings = torch.nn.functional.normalize(torch.rand(5, 4, requires_grad=True), dim=1)
    loss = train.triplet_loss(embeddings, identity, chunk, recording)
    assert torch.isfinite(loss) and loss > 0


def test_retrieval_is_within_the_chunk():
    from trackan.track.reid import train

    embeddings = torch.tensor([[1.0, 0], [1, 0], [0, 1], [0, 1]])
    scores = train.retrieval(embeddings, [0, 0, 1, 1], [0, 0, 0, 0])
    assert scores == {"queries": 4, "rank1": 100.0, "mAP": 100.0}
    with pytest.raises(ValueError):
        train.retrieval(embeddings, [0, 0, 1, 1], [0, 0, 1, 1])


def test_one_training_run_saves_a_loadable_checkpoint(tmp_path):
    from trackan.track.reid import train

    root = make_reid_release(tmp_path / "shard_1")
    out = tmp_path / "crops"
    crops.build([root], out, excluded=set(), stride=5, holdout=0.3)
    model = train.Backbone(_Net(), (16, 8), 0.5, 0.5, 1e-2, {"timm_arch": "stub"})
    report = train.train(model, out, tmp_path / "w.pt", epochs=1, p=4, k=2, workers=0)
    assert [row["epoch"] for row in report["history"]] == [0, 1]
    saved = torch.load(tmp_path / "w.pt", weights_only=True)
    assert saved["timm_arch"] == "stub" and "head.weight" in saved["state_dict"]
    assert json.loads((tmp_path / "w.json").read_text())["best_epoch"] == 1

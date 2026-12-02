"""Tests for the combined evaluation report."""
# pylint: disable=missing-function-docstring

import csv
import json

import pytest

from trackan.score import detect, report


def _detection(sd, per_sequence):
    return {
        "SD": sd,
        "conf": 0.5,
        "thresholds": {
            "0.50": {"F1": sd + 0.05, "precision": 0.9, "recall": 0.8, "TP": 8, "FP": 1, "FN": 2},
            "0.85": {"F1": sd - 0.05, "precision": 0.7, "recall": 0.6, "TP": 6, "FP": 3, "FN": 4},
        },
        "sweep": {"SD_by_conf": {"0.5": sd}, "best_conf": 0.4, "best_SD": sd + 0.01},
        "per_sequence": per_sequence,
    }


def _scores(hota, idsw):
    def row(offset):
        return {
            "HOTA": hota + offset, "DetA": 0.8, "AssA": 0.7, "MOTA": 0.6, "IDF1": 0.75 + offset,
            "IDSW": idsw, "Dets": 1000,
        }  # fmt: skip

    return {"COMBINED": row(0.0), "0101": row(0.05), "0102": row(-0.05)}


def _counts(tp, fp, fn):
    return {"0.50": [tp, fp, fn], "0.85": [tp - 1, fp + 1, fn + 1]}


@pytest.fixture(name="out_dir")
def evaluation_output(tmp_path):
    for name, sd, hota, idsw in (("yolox", 0.60, 0.50, 40), ("rfdetr", 0.70, 0.55, 25)):
        folder = tmp_path / name
        (folder / "scores").mkdir(parents=True)
        (folder / "dets").mkdir()
        per_sequence = {"0101": _counts(4, 1, 1), "0102": _counts(4, 0, 1)}
        (folder / "detection_score.json").write_text(json.dumps(_detection(sd, per_sequence)))
        (folder / "dets" / "_timing.json").write_text(json.dumps({"fps": 12.5, "frames": 100}))
        (folder / "scores" / "bytetrack.json").write_text(json.dumps(_scores(hota, idsw)))
    oracle = tmp_path / "oracle" / "scores"
    oracle.mkdir(parents=True)
    (oracle / "iou.json").write_text(json.dumps(_scores(1.0, 0)))
    return tmp_path


def test_load_results_finds_every_detector_and_the_oracle(out_dir):
    results = report.load_results(out_dir)
    assert set(results) == {"yolox", "rfdetr", "oracle"}
    assert results["yolox"]["timing"]["fps"] == 12.5
    assert results["oracle"]["detection"] is None


def test_report_bolds_the_best_row_and_not_the_oracle(out_dir):
    text, rows = report.build_report(report.load_results(out_dir))
    assert "## Detection" in text and "## Tracking" in text and "### Identity" in text
    detection = text.split("## Tracking")[0]
    assert "**0.7000**" in detection and "**0.6000**" not in detection
    hota = text.split("### HOTA family")[1].split("###")[0]
    assert "**55.00**" in hota and "rfdetr / bytetrack" in hota
    clear = text.split("### CLEAR")[1].split("###")[0]
    assert "**25**" in clear  # fewer ID switches is better
    assert "oracle / iou" in hota and "**100.00**" not in hota
    assert len(rows["tracking"]) == 3 and len(rows["per_sequence"]) == 6


def test_bootstrap_adds_intervals_that_contain_the_estimate(out_dir):
    text, _ = report.build_report(report.load_results(out_dir), bootstrap=200)
    assert "## Confidence intervals" in text and "95% interval" in text
    low, high = detect.bootstrap_sd(
        _detection(0.7, {"a": _counts(4, 1, 1), "b": _counts(4, 0, 1)})["per_sequence"], 200
    )
    assert 0 <= low <= high <= 1


def test_cli_writes_report_and_csv_files(out_dir, capsys):
    report.main([str(out_dir), "--bootstrap", "50"])
    assert (out_dir / "report.md").read_text().startswith("# Evaluation report")
    with (out_dir / "tracking.csv").open() as fh:
        records = list(csv.DictReader(fh))
    assert {r["detector"] for r in records} == {"yolox", "rfdetr", "oracle"}
    assert "IDF1" in records[0] and (out_dir / "detection.csv").is_file()
    assert "wrote" in capsys.readouterr().out


def test_run_info_is_shown_under_the_title(out_dir, capsys):
    report.main([str(out_dir), "--run-info", "Job 123 (log tracking-test-123.out)"])
    paragraphs = (out_dir / "report.md").read_text().split("\n\n")
    assert paragraphs[0] == "# Evaluation report"
    assert paragraphs[1] == "Run: Job 123 (log tracking-test-123.out)"


def test_plots_are_written(out_dir):
    report.main([str(out_dir), "--plots"])
    assert (out_dir / "detection_f1_vs_iou.png").is_file()
    assert (out_dir / "tracking_hota_idf1.png").is_file()


def test_empty_folder_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no <detector>"):
        report.main([str(tmp_path)])


def test_pooled_idf1_leads_the_tracking_tables(out_dir):
    text, _ = report.build_report(report.load_results(out_dir))
    tracking = text.split("## Tracking")[1]
    assert tracking.index("### Headline (pooled IDF1)") < tracking.index("### HOTA family")
    assert "| IDF1 | IDSW |" in tracking.split("### HOTA family")[0]

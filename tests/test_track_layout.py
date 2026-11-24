"""Keep the dependency graph of trackan.track one-way (see src/trackan/track/README.md).

trackan.data -> trackan.track.sequences -> {run_tracker, write_detections, yolox_bytetrack}
trackan.track.trackers and trackan.track.detector_backends are leaves
nothing imports the legacy trackan.track.yolox_bytetrack; baseline/ imports no tracking module
"""
# pylint: disable=missing-function-docstring

import subprocess
import sys

import pytest

LEGACY = "trackan.track.yolox_bytetrack"
CORE = (
    "trackan.track.sequences",
    "trackan.track.trackers",
    "trackan.track.detector_backends",
    "trackan.track.run_tracker",
    "trackan.track.write_detections",
)


def _loaded_after_import(module: str) -> set[str]:
    """Modules of trackan.track (and yolox) loaded by importing ``module`` in a fresh process."""
    code = (
        f"import sys, {module}\n"
        "print('\\n'.join(sorted(n for n in sys.modules "
        "if n == 'yolox' or n.startswith('yolox.') or n.startswith('trackan.track'))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(result.stdout.split())


@pytest.mark.parametrize("module", CORE)
def test_core_modules_do_not_import_the_legacy_fused_module_or_yolox(module):
    loaded = _loaded_after_import(module)
    assert LEGACY not in loaded
    assert not {n for n in loaded if n == "yolox" or n.startswith("yolox.")}


@pytest.mark.parametrize("module", ("trackan.track.trackers", "trackan.track.detector_backends"))
def test_leaf_modules_import_no_other_track_module(module):
    loaded = _loaded_after_import(module)
    assert {n for n in loaded if n.startswith("trackan.track")} <= {"trackan.track", module}


@pytest.mark.parametrize(
    "module",
    ("trackan.track.baseline.prepare_drive_release", "trackan.track.baseline.convert_viame_dive"),
)
def test_baseline_imports_no_tracking_module(module):
    loaded = _loaded_after_import(module)
    outside = {n for n in loaded if n.startswith("trackan.track") and ".baseline" not in n}
    assert outside <= {"trackan.track"}


def test_core_modules_import_only_their_documented_dependencies():
    loaded = _loaded_after_import("trackan.track.run_tracker")
    assert loaded >= {"trackan.track.sequences", "trackan.track.trackers"}
    assert "trackan.track.write_detections" not in loaded
    loaded = _loaded_after_import("trackan.track.write_detections")
    assert loaded >= {"trackan.track.sequences", "trackan.track.detector_backends"}
    assert "trackan.track.run_tracker" not in loaded and "trackan.track.trackers" not in loaded

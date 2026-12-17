import json
from pathlib import Path

from spatialmind.data.loaders import ManifestLoader


def test_manifest_loader(tmp_path: Path) -> None:
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    record = {
        "dataset": "sun_rgbd",
        "sample_id": "000001",
        "split": "train",
        "rgb_path": "data/rgb/000001.jpg",
    }
    (manifests / "train.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    samples = list(ManifestLoader(tmp_path, "train"))
    assert len(samples) == 1
    assert samples[0].dataset == "sun_rgbd"


def test_missing_manifest_is_empty(tmp_path: Path) -> None:
    assert list(ManifestLoader(tmp_path, "test")) == []

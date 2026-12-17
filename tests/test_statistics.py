from pathlib import Path

from spatialmind.data.statistics import DatasetStatistics


def test_statistics_for_missing_datasets(tmp_path: Path) -> None:
    report = DatasetStatistics.scan(tmp_path)
    assert report["root"] == str(tmp_path.resolve())
    assert report["datasets"] == {}

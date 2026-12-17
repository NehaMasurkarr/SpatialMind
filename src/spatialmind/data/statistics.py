from __future__ import annotations

from pathlib import Path
from typing import Any


def human_size(size_bytes: int) -> str:
    size = float(size_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TiB"


class DatasetStatistics:
    @staticmethod
    def scan(root: Path) -> dict[str, Any]:
        report: dict[str, Any] = {
            "root": str(root.resolve()),
            "datasets": {},
        }

        for name in ("sun_rgbd", "nyu_depth_v2"):
            dataset_dir = root / "raw" / name
            if not dataset_dir.exists():
                continue
            files = [path for path in dataset_dir.rglob("*") if path.is_file()]
            size = sum(path.stat().st_size for path in files)
            report["datasets"][name] = {
                "file_count": len(files),
                "size_bytes": size,
                "size_human": human_size(size),
            }

        report["prepared"] = {}
        prepared_root = root / "prepared"
        if prepared_root.exists():
            for dataset_dir in sorted(path for path in prepared_root.iterdir() if path.is_dir()):
                files = [path for path in dataset_dir.rglob("*") if path.is_file()]
                size = sum(path.stat().st_size for path in files)
                report["prepared"][dataset_dir.name] = {
                    "file_count": len(files),
                    "size_bytes": size,
                    "size_human": human_size(size),
                }

        downloads = root / "downloads"
        if downloads.exists():
            files = [path for path in downloads.rglob("*") if path.is_file()]
            report["downloads"] = {
                "file_count": len(files),
                "size_bytes": sum(path.stat().st_size for path in files),
                "files": [path.name for path in sorted(files)],
            }
        return report

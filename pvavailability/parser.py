"""遥测 CSV 流式解析。

列约定（表头）::

    seq,correction,station,bucket,capture,health

逐行生成字典，不把整份文件读入内存，配合引擎的增量摄入控制峰值内存。
"""

from __future__ import annotations

import csv
from typing import Iterator

REQUIRED_COLUMNS = ("seq", "correction", "station", "bucket", "capture", "health")


def iter_telemetry(path: str) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"CSV 缺少必需列: {sorted(missing)}")
        for row in reader:
            yield {k: row[k] for k in REQUIRED_COLUMNS}

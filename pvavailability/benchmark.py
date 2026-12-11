"""19 万级单进程基准：吞吐、去重计数、单笔晚到延迟、峰值内存。

独立子进程运行，使 ru_maxrss 只反映本引擎进程，不含测试框架开销。

用法::

    python -m pvavailability.benchmark          # 输出 JSON 结果
"""

from __future__ import annotations

import json
import resource
import time

from .engine import AvailabilityEngine
from .naive import NaiveMeanEstimator
from .synth import (
    DEFAULT_CORRECTIONS,
    DEFAULT_DUPLICATES,
    DEFAULT_N_STATIONS,
    DEFAULT_RECORDS_PER_STATION,
    DEFAULT_STALE,
    DEFAULT_INVALID,
    generate_stream,
)


def run() -> dict:
    engine = AvailabilityEngine()
    naive = NaiveMeanEstimator(dedupe=True)
    counts = {"accepted": 0, "duplicate": 0, "stale": 0, "invalid": 0}
    total_packets = 0

    t0 = time.perf_counter()
    for r in generate_stream():
        total_packets += 1
        counts[engine.ingest_row(r)] += 1
        try:
            naive.add(r)
        except ValueError:
            pass
    elapsed = time.perf_counter() - t0

    # 单笔晚到订正刷新（热路径计时，重复 200 次取最差值）
    station = engine.stations[0]
    worst = 0.0
    for k in range(200):
        t1 = time.perf_counter()
        outcome = engine.ingest(
            station, seq=k + 1, correction=99, bucket="L2",
            capture="0.4000", health="0.8100",
        )
        worst = max(worst, time.perf_counter() - t1)
        assert outcome == "accepted"

    # 查询耗时也记录（延迟归并）
    t1 = time.perf_counter()
    sample = {s: engine.availability(s) for s in engine.stations}
    query_elapsed = time.perf_counter() - t1

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    unique_valid = DEFAULT_N_STATIONS * DEFAULT_RECORDS_PER_STATION
    late_update_probes = 200
    # 合法独立包 = 基础唯一记录 + 晚到订正（覆盖更新）；
    # 基准另做 200 笔晚到刷新探测，同为覆盖更新，计入 accepted
    accepted_packets = unique_valid + DEFAULT_CORRECTIONS + late_update_probes
    return {
        "total_packets": total_packets,
        "counts": counts,
        "engine_counters": {
            "accepted": engine.accepted_packets,
            "duplicate": engine.duplicate_packets,
            "stale": engine.stale_packets,
            "invalid": engine.invalid_records,
        },
        "unique_valid_records": unique_valid,
        "collision_packets": DEFAULT_DUPLICATES + DEFAULT_STALE,
        "expected_accepted": accepted_packets,
        "ingest_seconds": round(elapsed, 4),
        "single_update_worst_ms": round(worst * 1000.0, 4),
        "all_station_query_seconds": round(query_elapsed, 4),
        "peak_rss_mb": round(peak_mb, 2),
        "station_count": len(engine.stations),
        "dead_station_ratable": engine.is_ratable("PV-DEAD"),
        "sample_availability": dict(list(sample.items())[:3]),
        "correction_packets": DEFAULT_CORRECTIONS,
        "invalid_budget": DEFAULT_INVALID + 50,
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))

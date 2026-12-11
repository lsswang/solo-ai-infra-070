"""命令行：跑全量遥测并输出校正对照报告与索赔裁决。

用法::

    python -m pvavailability.cli --telemetry data.csv --report report.json
    python -m pvavailability.cli --synth                       # 内置 19 万合成数据
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time

from .claims import ClaimDesk
from .engine import AvailabilityEngine
from .naive import NaiveMeanEstimator
from .parser import iter_telemetry
from .synth import generate_stream


def _peak_mb() -> float:
    # Linux ru_maxrss 单位 KB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run(rows, decimal_places: int = 30) -> dict:
    engine = AvailabilityEngine(decimal_places=decimal_places)
    naive_raw = NaiveMeanEstimator(dedupe=False, decimal_places=decimal_places)
    naive_dedup = NaiveMeanEstimator(dedupe=True, decimal_places=decimal_places)

    t0 = time.perf_counter()
    counts = {"accepted": 0, "duplicate": 0, "stale": 0, "invalid": 0}
    for row in rows:
        counts[engine.ingest_row(row)] += 1
        try:
            naive_raw.add(row)
        except ValueError:
            pass
        try:
            naive_dedup.add(row)
        except ValueError:
            pass
    elapsed = time.perf_counter() - t0

    report = {
        "ingest_seconds": round(elapsed, 4),
        "packets": sum(counts.values()),
        "outcome": counts,
        "engine_counters": {
            "accepted": engine.accepted_packets,
            "duplicate": engine.duplicate_packets,
            "stale": engine.stale_packets,
            "invalid": engine.invalid_records,
        },
        "peak_rss_mb": round(_peak_mb(), 2),
        "stations": {},
    }

    for station in engine.stations:
        frac = engine.availability_fraction(station)
        report["stations"][station] = {
            "ratable": frac is not None,
            "availability_corrected": engine.availability(station),
            "naive_mean_raw": naive_raw.mean(station),
            "naive_mean_dedup": naive_dedup.mean(station),
            "valid_records": engine.summary()[station]["valid_records"],
            "version": engine.station_version(station),
        }
    return report, engine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="光伏电站可用率引擎与索赔台")
    parser.add_argument("--telemetry", help="遥测 CSV 路径；缺省用内置合成数据")
    parser.add_argument("--report", help="报告 JSON 输出路径；缺省打印到 stdout")
    parser.add_argument("--places", type=int, default=30, help="十进制小数位数")
    parser.add_argument("--synth", action="store_true", help="强制使用内置合成数据")
    args = parser.parse_args(argv)

    if args.telemetry:
        rows = iter_telemetry(args.telemetry)
    else:
        rows = generate_stream()

    (report, engine) = run(rows, decimal_places=args.places)

    # 索赔台演示：前两个可评电站分别挂豁免锁 / 零额度厂商
    desk = ClaimDesk(engine, health_threshold="0.95", decimal_places=args.places)
    for vendor, quota in (("VENDOR-A", 5), ("VENDOR-B", 0)):
        desk.register_vendor(vendor, quota)
    ratable = [s for s in engine.stations if engine.is_ratable(s)]
    if ratable:
        desk.bind_station(ratable[0], "VENDOR-A")
        desk.set_curtailment_lock(ratable[0], True)
    if len(ratable) > 1:
        desk.bind_station(ratable[1], "VENDOR-B")
    claim_rows = []
    for station in ratable[:4]:
        if station not in [ratable[0], ratable[1]]:
            desk.bind_station(station, "VENDOR-A")
        letter = desk.evaluate(station)
        claim_rows.append({"station": station, "decision": letter.decision.value})
    report["claims_demo"] = claim_rows

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"报告已写入 {args.report}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

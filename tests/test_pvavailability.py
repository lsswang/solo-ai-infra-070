"""验收测试：去重、非法剔除、精确还原、不变性、重排拆块、索赔台、性能内存。"""

from __future__ import annotations

import dataclasses
import time
from fractions import Fraction

import pytest

from pvavailability.claims import ClaimDesk, ClaimLetter, Decision, StaleVersionError
from pvavailability.engine import AvailabilityEngine, InvalidRecord
from pvavailability.exact import parse_rational, rational_to_decimal
from pvavailability.naive import NaiveMeanEstimator
from pvavailability.synth import generate, resample_batches

PL = 30


def row(station, seq, correction=1, bucket="L3", capture="0.5000", health="0.9000"):
    return {
        "station": station, "seq": str(seq), "correction": str(correction),
        "bucket": bucket, "capture": capture, "health": health,
    }


# -------------------------------------------------------------------------- #
# 精确数工具
# -------------------------------------------------------------------------- #
class TestExact:
    def test_decimal_not_float(self):
        assert parse_rational("0.1") == (1, 10)
        assert parse_rational("50") == (50, 1)
        assert rational_to_decimal(1, 3, 6) == "0.333333"
        assert rational_to_decimal(2, 3, 6) == "0.666667"   # half-up
        assert rational_to_decimal(9, 10, PL) == "0." + "9" + "0" * (PL - 1)

    def test_scientific_notation(self):
        assert parse_rational("1.5e-2") == (3, 200)
        assert parse_rational("2E3") == (2000, 1)

    @pytest.mark.parametrize("bad", ["nan", "inf", "0x10", "1.2.3", "", "  "])
    def test_reject_garbage(self, bad):
        with pytest.raises(ValueError):
            parse_rational(bad)


# -------------------------------------------------------------------------- #
# 去重 / 订正 / 旧版
# -------------------------------------------------------------------------- #
class TestDedup:
    def test_duplicate_stale_correction(self):
        eng = AvailabilityEngine()
        assert eng.ingest_row(row("S", 1, correction=1, health="0.8000")) == "accepted"
        assert eng.ingest_row(row("S", 1, correction=1, health="0.8000")) == "duplicate"
        assert eng.ingest_row(row("S", 1, correction=0, health="0.1000")) == "stale"
        assert eng.ingest_row(row("S", 1, correction=2, health="0.6000")) == "accepted"
        assert eng.duplicate_packets == 1
        assert eng.stale_packets == 1
        # 旧版极端值 0.1 从未生效；当前唯一有效记录是订正后的 0.6
        assert eng.availability_fraction("S") == Fraction(6, 10)
        assert eng.summary()["S"]["valid_records"] == 1

    def test_correction_replaces_statistics(self):
        eng = AvailabilityEngine()
        eng.ingest_row(row("S", 1, correction=1, capture="0.2000", health="0.5000"))
        eng.ingest_row(row("S", 2, correction=1, capture="1.0000", health="1.0000"))
        before = eng.availability_fraction("S")
        # 订正 seq=1：捕获与健康同时换新
        eng.ingest_row(row("S", 1, correction=2, capture="0.4000", health="0.7000"))
        # 与全新引擎只摄入两条终态记录逐位一致
        ref = AvailabilityEngine()
        ref.ingest_row(row("S", 1, correction=2, capture="0.4000", health="0.7000"))
        ref.ingest_row(row("S", 2, correction=1, capture="1.0000", health="1.0000"))
        assert eng.availability("S") == ref.availability("S")
        assert before != ref.availability_fraction("S")


# -------------------------------------------------------------------------- #
# 非法记录 / 不可评
# -------------------------------------------------------------------------- #
class TestInvalid:
    @pytest.mark.parametrize("capture", ["0.0000", "-0.1000", "1.2000", "nan"])
    def test_bad_capture(self, capture):
        eng = AvailabilityEngine()
        assert eng.ingest_row(row("S", 1, capture=capture)) == "invalid"
        assert not eng.is_ratable("S")

    @pytest.mark.parametrize("health", ["1.0100", "-0.0100", "inf"])
    def test_bad_health(self, health):
        eng = AvailabilityEngine()
        assert eng.ingest_row(row("S", 1, health=health)) == "invalid"

    def test_all_invalid_station_unratable(self):
        eng = AvailabilityEngine()
        for i in range(10):
            assert eng.ingest_row(row("DEAD", i + 1, capture="0.0000")) == "invalid"
        assert "DEAD" in eng.stations
        assert eng.is_ratable("DEAD") is False
        assert eng.availability("DEAD") is None


# -------------------------------------------------------------------------- #
# 精确性与不变性
# -------------------------------------------------------------------------- #
class TestExactInvariants:
    def test_constant_observations_exact(self):
        """全体有效观测恒等同一常数 → 结果精确等于该常数。"""
        eng = AvailabilityEngine()
        for i, p in enumerate(["0.1000", "0.3333", "0.5000", "0.9700", "1.0000"]):
            eng.ingest_row(row("S", i + 1, capture=p, health="0.9000"))
        expected = "0." + "9" + "0" * (PL - 1)
        assert eng.availability("S") == expected
        assert eng.availability_fraction("S") == Fraction(9, 10)

    def test_manual_ipw_fraction(self):
        # h=0.8,p=0.2 与 h=0.9,p=0.4 → 5/6
        eng = AvailabilityEngine()
        eng.ingest_row(row("S", 1, capture="0.2000", health="0.8000"))
        eng.ingest_row(row("S", 2, capture="0.4000", health="0.9000"))
        assert eng.availability_fraction("S") == Fraction(5, 6)
        assert eng.availability("S", places=6) == "0.833333"

    def test_capture_scaling_invariance(self):
        """各档捕获比例整体等比缩放，IPW 结果不变。"""
        a, b = AvailabilityEngine(), AvailabilityEngine()
        pairs = [("0.2000", "0.8000"), ("0.4000", "0.9000"), ("1.0000", "0.7500")]
        for i, (p, h) in enumerate(pairs):
            a.ingest_row(row("S", i + 1, capture=p, health=h))
        for i, (p, h) in enumerate(pairs):
            # 全部捕获比例除以 2（仍为 (0,1] 内合法值）
            num, den = parse_rational(p)
            scaled = rational_to_decimal(num, den * 2, 4)
            b.ingest_row(row("S", i + 1, capture=scaled, health=h))
        assert a.availability("S") == b.availability("S")

    def test_unit_dimension_invariance(self):
        """比例与百分数两种量纲写法归约为同一有理数。"""
        a, b = AvailabilityEngine(), AvailabilityEngine()
        a.ingest_row(row("S", 1, capture="0.5000", health="0.8000"))
        a.ingest_row(row("S", 2, capture="0.2500", health="0.6000"))
        b.ingest_row(row("S", 1, capture="50.00%", health="0.8000"))
        b.ingest_row(row("S", 2, capture="25.00%", health="0.6000"))
        assert a.availability("S") == b.availability("S")

    def test_reorder_and_batch_equivalence(self):
        rows = generate(n_stations=4, records_per_station=400, duplicates=600,
                        stale=200, invalid=80, include_dead_station=True)
        ref = AvailabilityEngine()
        ref.ingest_batch(rows)
        expected = {s: ref.availability(s) for s in ref.stations}

        # 乱序 + 切 7 批
        for batch in resample_batches(rows, 7):
            eng = AvailabilityEngine()
        eng = AvailabilityEngine()
        for batch in resample_batches(rows, 7):
            eng.ingest_batch(batch)
        assert {s: eng.availability(s) for s in eng.stations} == expected
        # 逆序摄入同样一致
        rev = AvailabilityEngine()
        rev.ingest_batch(list(reversed(rows)))
        assert {s: rev.availability(s) for s in rev.stations} == expected

    def test_matches_independent_fraction_reference(self):
        """独立用 Fraction 直接重算，逐位比对 30 位标尺。"""
        rows = generate(n_stations=3, records_per_station=300, duplicates=200,
                        stale=100, invalid=50, include_dead_station=False)
        eng = AvailabilityEngine()
        eng.ingest_batch(rows)
        # 独立参考实现：自行去重后直接 Fraction 加权
        latest: dict[tuple, dict] = {}
        for r in rows:
            key = (r["station"], int(r["seq"]))
            corr = int(r["correction"])
            try:
                hn, hd = parse_rational(r["health"])
                cn, cd = AvailabilityEngine._parse_capture(r["capture"])
            except ValueError:
                continue
            if not (0 <= hn <= hd) or cn <= 0 or cn > cd:
                continue
            if key not in latest or corr > latest[key]["corr"]:
                latest[key] = {"corr": corr, "h": Fraction(hn, hd), "p": Fraction(cn, cd)}
        ref: dict[str, Fraction] = {}
        for (station, _), v in latest.items():
            w = 1 / v["p"]
            ref[station] = ref.get(station, Fraction(0))
        agg: dict[str, tuple[Fraction, Fraction]] = {}
        for (station, _), v in latest.items():
            wh = v["h"] / v["p"]
            w = 1 / v["p"]
            old = agg.get(station, (Fraction(0), Fraction(0)))
            agg[station] = (old[0] + wh, old[1] + w)
        for station, (wh, w) in agg.items():
            frac = wh / w
            assert eng.availability_fraction(station) == frac
            assert eng.availability(station) == rational_to_decimal(
                frac.numerator, frac.denominator, PL
            )


# -------------------------------------------------------------------------- #
# 抽采偏斜揭露
# -------------------------------------------------------------------------- #
class TestBiasExposure:
    def _skewed_rows(self):
        rows = [row("S", 1, bucket="L1", capture="0.1000", health="0.5000")]
        for i in range(4):
            rows.append(row("S", i + 2, bucket="L5", capture="1.0000", health="0.9900"))
        # 再灌同包重传，进一步抬高未去重均值
        rows += [dict(rows[-1]), dict(rows[-1])]
        return rows

    def test_naive_overstates_corrected(self):
        rows = self._skewed_rows()
        eng = AvailabilityEngine()
        eng.ingest_batch(rows)
        raw = NaiveMeanEstimator(dedupe=False)
        dedup = NaiveMeanEstimator(dedupe=True)
        for r in rows:
            raw.add(r)
            dedup.add(r)
        corrected = eng.availability_fraction("S")
        # 手算：(0.5/0.1 + 4*0.99) / (10 + 4) = 8.96/14 = 0.64
        assert corrected == Fraction(16, 25)
        assert corrected < dedup.mean_fraction("S") < raw.mean_fraction("S")
        assert raw.mean_fraction("S") > Fraction(89, 100)  # 虚抬到近九成


# -------------------------------------------------------------------------- #
# 索赔台
# -------------------------------------------------------------------------- #
class TestClaimDesk:
    def _low_station_engine(self):
        eng = AvailabilityEngine()
        eng.ingest_row(row("S1", 1, bucket="L1", capture="0.1000", health="0.5000"))
        for i in range(3):
            eng.ingest_row(row("S1", i + 2, bucket="L5", capture="1.0000", health="0.9000"))
        return eng  # 校正可用率 0.64，低于 0.95

    def test_claim_lifecycle_reversal_and_immutability(self):
        eng = self._low_station_engine()
        desk = ClaimDesk(eng, health_threshold="0.95")
        desk.register_vendor("VA", 5)
        desk.bind_station("S1", "VA")

        v0 = eng.station_version("S1")
        first = desk.evaluate("S1", engine_version=v0)
        assert first.decision is Decision.CLAIM_FILED
        assert desk.quota_remaining("VA") == 4

        # 晚到订正把可用率抬回健康线
        for i in range(4):
            eng.ingest_row(row("S1", i + 1, correction=2,
                               bucket="L5", capture="1.0000", health="0.9900"))
        # 旧快照未同步：仍拿 v0 裁决必须被拒，且不得产生新函、不扣额度
        with pytest.raises(StaleVersionError):
            desk.evaluate("S1", engine_version=v0)
        assert len(desk.letters("S1")) == 1
        assert desk.quota_remaining("VA") == 4

        second = desk.evaluate("S1")
        assert second.decision is Decision.HEALTHY_EXEMPT
        assert desk.quota_remaining("VA") == 4  # 健康免赔不扣额度

        # 旧索赔函封存永不改动
        assert first.decision is Decision.CLAIM_FILED
        with pytest.raises(dataclasses.FrozenInstanceError):
            first.decision = Decision.HEALTHY_EXEMPT  # type: ignore[misc]
        assert desk.verify_chain("S1")
        letters = desk.letters("S1")
        assert len(letters) == 2 and letters[0] is first

        # 篡改任何旧函 → 链验签失败
        tampered = dataclasses.replace(letters[0], reason="被篡改")
        desk._letters["S1"][0] = tampered
        assert desk.verify_chain("S1") is False

    def test_curtailment_quota_and_peer(self):
        eng = self._low_station_engine()
        # 同结构复制出 S2/S3/S4
        for target in ("S2", "S3", "S4"):
            eng.ingest_row(row(target, 1, bucket="L1", capture="0.1000", health="0.5000"))
            for i in range(3):
                eng.ingest_row(row(target, i + 2, bucket="L5", capture="1.0000", health="0.9000"))

        desk = ClaimDesk(eng, health_threshold="0.95")
        desk.register_vendor("VA", 5)
        desk.register_vendor("VB", 0)       # 厂商额度已扣光
        for s in ("S1", "S3", "S4"):
            desk.bind_station(s, "VA")
        desk.bind_station("S2", "VB")

        desk.set_curtailment_lock("S1", True)
        assert desk.evaluate("S1").decision is Decision.CURTAILMENT_EXEMPT
        assert desk.evaluate("S2").decision is Decision.QUOTA_PENDING
        # 旁站：未豁免且有额度，照常立项
        peer = desk.evaluate("S3")
        assert peer.decision is Decision.CLAIM_FILED
        assert desk.quota_remaining("VA") == 4
        assert desk.evaluate("S4").decision is Decision.CLAIM_FILED

    def test_unratable_station(self):
        eng = AvailabilityEngine()
        eng.ingest_row(row("DEAD", 1, capture="0.0000"))
        desk = ClaimDesk(eng)
        letter = desk.evaluate("DEAD")
        assert letter.decision is Decision.UNRATABLE
        assert letter.availability is None


# -------------------------------------------------------------------------- #
# 性能 / 内存 / 单笔延迟（子进程独立测量单进程峰值）
# -------------------------------------------------------------------------- #
class TestPerformance:
    def test_full_scale_throughput_memory_and_latency(self):
        import json
        import subprocess
        import sys

        proc = subprocess.run(
            [sys.executable, "-m", "pvavailability.benchmark"],
            cwd=__import__("pathlib").Path(__file__).resolve().parent.parent,
            capture_output=True, text=True, timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        result = json.loads(proc.stdout)

        # 去重口径：17,000 重传 + 5,000 旧版；5,000 订正全部生效
        assert result["total_packets"] >= 190_000
        assert result["engine_counters"]["duplicate"] == 17_000
        assert result["engine_counters"]["stale"] == 5_000
        assert result["engine_counters"]["invalid"] == result["invalid_budget"]
        assert result["engine_counters"]["accepted"] == result["expected_accepted"]
        # 去重后唯一样本数 = 基础唯一记录 + 独立非法流水（非法者不入统计）
        assert result["ingest_seconds"] < 2.5, result
        assert result["single_update_worst_ms"] < 0.5, result
        assert result["peak_rss_mb"] < 68.0, result
        assert result["dead_station_ratable"] is False
        for value in result["sample_availability"].values():
            assert value is not None and value.startswith("0.")

    def test_late_update_much_faster_than_full_rescan(self):
        """同进程小规模对比：单笔晚到刷新远快于全表重扫。"""
        from pvavailability.synth import generate

        rows = generate(n_stations=3, records_per_station=800, duplicates=300,
                        stale=100, invalid=40, include_dead_station=False)
        eng = AvailabilityEngine()
        eng.ingest_batch(rows)

        t0 = time.perf_counter()
        eng.ingest_row(row("PV-001", 1, correction=9, health="0.8100"))
        incremental = time.perf_counter() - t0

        t0 = time.perf_counter()
        rebuilt = AvailabilityEngine()
        rebuilt.ingest_batch(rows)
        rebuilt.ingest_row(row("PV-001", 1, correction=9, health="0.8100"))
        full_rescan = time.perf_counter() - t0
        assert incremental * 50 < full_rescan

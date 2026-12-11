"""逆概率加权（IPW）可用率引擎。

偏斜来源：阴雨低辐照档网关捕获比例 ``p`` 低，留存观测系统性偏向
高健康档，直接对留存健康度算术平均会高估电站可用率。

无偏校正（Hajek 估计量，精确有理实现）::

    A = sum(h_i / p_i) / sum(1 / p_i)

实现要点
--------
1. 主键 ``(电站, 流水号)`` 去重，订正号大者覆盖、相等判重传丢弃、
   更小判旧版载荷丢弃；覆盖时先做反向增量再原地覆写，全程 O(1)。
2. 健康度在摄入边界一次性定标为整数（``HEALTH_SCALE = 10**18``），
   捕获比例解析为约分有理数并驻留共享表；摄入热路径只有字典定位与
   整数加减，不创建 Fraction、不做大整数 gcd。
3. 去重槽位用引擎级全局 ``array`` 紧凑承载，去重索引只有一个字典；
   充分统计量按复合整数键 ``(辐照档, 捕获比例)`` 分组，只存两个整数
   ``(记录数 n, 定标健康和 H)``，Fraction 仅在查询时延迟归并，
   精确数对象数量与唯一分组数同阶，严控峰值内存。
4. 单条晚到订正只动一个去重槽位与一个分组，不做全表重扫。
"""

from __future__ import annotations

from array import array
from fractions import Fraction
from math import gcd
from typing import Iterable

from .exact import parse_rational, parse_scaled, rational_to_decimal
from .hashing import OpenAddressIndex

# 健康度定标：1.0 -> 10^18，摄入后全程整数
HEALTH_SCALE = 10**18
# 复合分组键位宽：低 20 位捕获比例 id，其后 8 位辐照档 id，高位电站 id
_CAPTURE_BITS = 20
_CAPTURE_MASK = (1 << _CAPTURE_BITS) - 1
_BUCKET_BITS = 8


class InvalidRecord(ValueError):
    """捕获比例 / 健康度非法或字段缺失。"""


class AvailabilityEngine:
    """按电站聚合的精确可用率引擎（紧凑内存布局）。"""

    def __init__(self, decimal_places: int = 30) -> None:
        # 所有出现过的电站标识（含仅有非法记录者），用于把无有效记录电站标为不可评
        self._seen_stations: set[str] = set()
        self._station_ids: dict[str, int] = {}
        self._station_names: list[str] = []
        self._station_valid: dict[int, int] = {}
        self._station_slots: dict[int, int] = {}

        # 全局去重槽位：四个并行定长数组 + 紧凑开放寻址索引（零元组键对象）
        self._seq_index = OpenAddressIndex()
        self._slot_correction: array = array("i")
        self._slot_health: array = array("q")
        self._slot_capture: array = array("i")
        self._slot_bucket: array = array("i")

        # 全局分组充分统计量：复合键 ((sid, bid, cid)) -> (n, H)，单字典摊薄槽位开销
        self._groups: dict[int, tuple[int, int]] = {}

        # 驻留共享字典：辐照档 / 捕获比例各只存一份，槽位只引用整数 id
        self._bucket_ids: dict[object, int] = {}
        self._capture_fracs: list[tuple[int, int]] = []
        self._capture_ids: dict[tuple[int, int], int] = {}

        self.decimal_places = decimal_places
        # 查询缓存：station -> (版本, Fraction)；任何摄入即失效
        self._cache: dict[str, tuple[int, Fraction]] = {}
        self._version: dict[str, int] = {}
        self.invalid_records = 0
        self.duplicate_packets = 0
        self.stale_packets = 0
        self.accepted_packets = 0

    # ------------------------------------------------------------------ #
    # 驻留共享
    # ------------------------------------------------------------------ #
    def _station_id(self, station: str) -> int:
        sid = self._station_ids.get(station)
        if sid is None:
            sid = len(self._station_names)
            self._station_ids[station] = sid
            self._station_names.append(station)
        return sid

    def _bucket_id(self, bucket: object) -> int:
        bid = self._bucket_ids.get(bucket)
        if bid is None:
            bid = len(self._bucket_ids)
            self._bucket_ids[bucket] = bid
        return bid

    def _capture_id(self, frac: tuple[int, int]) -> int:
        cid = self._capture_ids.get(frac)
        if cid is None:
            cid = len(self._capture_fracs)
            self._capture_ids[frac] = cid
            self._capture_fracs.append(frac)
        return cid

    @staticmethod
    def _parse_capture(text: str) -> tuple[int, int]:
        """捕获比例 -> 约分有理数；支持百分号单位（``50%`` 等同 ``0.5``）。"""
        t = text.strip()
        if t.endswith("%"):
            num, den = parse_rational(t[:-1])
            den *= 100
            g = gcd(abs(num), den)
            return num // g, den // g
        return parse_rational(t)

    # ------------------------------------------------------------------ #
    # 摄入
    # ------------------------------------------------------------------ #
    def ingest(
        self,
        station: str,
        seq: int,
        correction: int,
        bucket: object,
        capture: str,
        health: str,
    ) -> str:
        """摄入一条遥测，返回处置结果 ``accepted|duplicate|stale|invalid``。

        非法记录（捕获比例不在 (0,1]、健康度不在 [0,1]、解析失败）不计入
        任何电站统计；全站无有效记录时该电站判为不可评。
        """
        if not isinstance(station, str) or not station:
            raise InvalidRecord("电站标识缺失")
        self._seen_stations.add(station)
        try:
            seq = int(seq)
            correction = int(correction)
            h_scaled = parse_scaled(str(health).strip(), 18)
            cn, cd = self._parse_capture(str(capture))
        except (ValueError, TypeError) as exc:
            self.invalid_records += 1
            raise InvalidRecord(
                f"记录解析失败 station={station} seq={seq}: {exc}"
            ) from exc

        if not (0 <= h_scaled <= HEALTH_SCALE):
            self.invalid_records += 1
            raise InvalidRecord(f"健康度越界 station={station} seq={seq}: {health}")
        if cn <= 0 or cn > cd:
            self.invalid_records += 1
            raise InvalidRecord(
                f"捕获比例非法（须满足 0<p<=1）station={station} seq={seq}: {capture}"
            )

        sid = self._station_id(station)
        bid = self._bucket_id(bucket)
        cid = self._capture_id((cn, cd))
        group_key = self._group_key(sid, bid, cid)
        slot = self._seq_index.get(sid, seq)

        if slot >= 0:
            old_corr = self._slot_correction[slot]
            if correction < old_corr:
                self.stale_packets += 1
                return "stale"
            if correction == old_corr:
                self.duplicate_packets += 1
                return "duplicate"
            # 订正号更大：旧值反向移出，槽位原地覆写
            old_h = self._slot_health[slot]
            old_key = self._group_key(
                sid, self._slot_bucket[slot], self._slot_capture[slot]
            )
            self._group_remove(old_key, old_h)
            self._station_valid[sid] -= 1
            self._slot_correction[slot] = correction
            self._slot_health[slot] = h_scaled
            self._slot_capture[slot] = cid
            self._slot_bucket[slot] = bid
        else:
            slot = len(self._slot_correction)
            self._slot_correction.append(correction)
            self._slot_health.append(h_scaled)
            self._slot_capture.append(cid)
            self._slot_bucket.append(bid)
            self._seq_index.put(sid, seq, slot)
            self._station_slots[sid] = self._station_slots.get(sid, 0) + 1

        self._group_add(group_key, h_scaled)
        self._station_valid[sid] = self._station_valid.get(sid, 0) + 1
        self.accepted_packets += 1
        self._version[station] = self._version.get(station, 0) + 1
        self._cache.pop(station, None)
        return "accepted"

    def _group_key(self, sid: int, bid: int, cid: int) -> int:
        return (sid << (_CAPTURE_BITS + _BUCKET_BITS)) | (bid << _CAPTURE_BITS) | cid

    def _group_add(self, key: int, h_scaled: int) -> None:
        n, h_sum = self._groups.get(key, (0, 0))
        self._groups[key] = (n + 1, h_sum + h_scaled)

    def _group_remove(self, key: int, h_scaled: int) -> None:
        n, h_sum = self._groups[key]
        if n == 1:
            del self._groups[key]
        else:
            self._groups[key] = (n - 1, h_sum - h_scaled)

    def ingest_row(self, row: dict) -> str:
        """字典行入口（配合 :mod:`pvavailability.parser`），非法行返回 ``invalid``。"""
        try:
            return self.ingest(
                row["station"],
                row["seq"],
                row["correction"],
                row["bucket"],
                row["capture"],
                row["health"],
            )
        except InvalidRecord:
            return "invalid"

    def ingest_batch(self, rows: Iterable[dict]) -> dict[str, int]:
        """批量摄入，返回各类处置计数。"""
        counts = {"accepted": 0, "duplicate": 0, "stale": 0, "invalid": 0}
        for row in rows:
            counts[self.ingest_row(row)] += 1
        return counts

    # ------------------------------------------------------------------ #
    # 查询（延迟精确归并）
    # ------------------------------------------------------------------ #
    @property
    def stations(self) -> list[str]:
        return sorted(self._seen_stations)

    def station_version(self, station: str) -> int:
        return self._version.get(station, 0)

    def is_ratable(self, station: str) -> bool:
        sid = self._station_ids.get(station)
        return sid is not None and self._station_valid.get(sid, 0) > 0

    def _aggregates(self, sid: int) -> tuple[Fraction, Fraction]:
        """把分组整数统计量延迟归并为精确有理的 (加权健康和, 权重和)。

        分组 g 内 n 条记录共享 p=cn/cd、定标健康和 H：
            权重和      += n * cd / cn
            加权健康和  += H * cd / cn / SCALE
        """
        weighted_health = Fraction(0)
        weight = Fraction(0)
        sid_hi = sid << (_CAPTURE_BITS + _BUCKET_BITS)
        sid_next = (sid + 1) << (_CAPTURE_BITS + _BUCKET_BITS)
        for key, (n, h_sum) in self._groups.items():
            if not (sid_hi <= key < sid_next):
                continue
            cid = key & _CAPTURE_MASK
            cn, cd = self._capture_fracs[cid]
            weight += Fraction(n * cd, cn)
            weighted_health += Fraction(h_sum * cd, cn * HEALTH_SCALE)
        return weighted_health, weight

    def availability_fraction(self, station: str) -> Fraction | None:
        """精确可用率（Fraction）；无有效记录返回 ``None``（不可评）。"""
        sid = self._station_ids.get(station)
        if sid is None or self._station_valid.get(sid, 0) == 0:
            return None
        ver = self._version[station]
        cached = self._cache.get(station)
        if cached is not None and cached[0] == ver:
            return cached[1]

        weighted_health, weight = self._aggregates(sid)
        result = weighted_health / weight
        self._cache[station] = (ver, result)
        return result

    def availability(self, station: str, places: int | None = None) -> str | None:
        """十进制高精标尺字符串；不可评返回 ``None``。"""
        frac = self.availability_fraction(station)
        if frac is None:
            return None
        return rational_to_decimal(
            frac.numerator,
            frac.denominator,
            self.decimal_places if places is None else places,
        )

    def bucket_breakdown(self, station: str) -> dict[object, Fraction]:
        """各辐照档内部的精确可用率 A_b = (W_h,b) / (W_b)。"""
        sid = self._station_ids.get(station)
        if sid is None:
            return {}
        per_bucket: dict[int, list[Fraction]] = {}
        sid_hi = sid << (_CAPTURE_BITS + _BUCKET_BITS)
        sid_next = (sid + 1) << (_CAPTURE_BITS + _BUCKET_BITS)
        for key, (n, h_sum) in self._groups.items():
            if not (sid_hi <= key < sid_next):
                continue
            cid = key & _CAPTURE_MASK
            bid = (key >> _CAPTURE_BITS) & ((1 << _BUCKET_BITS) - 1)
            cn, cd = self._capture_fracs[cid]
            acc = per_bucket.setdefault(bid, [Fraction(0), Fraction(0)])
            acc[0] += Fraction(h_sum * cd, cn * HEALTH_SCALE)
            acc[1] += Fraction(n * cd, cn)
        id_to_bucket = {v: k for k, v in self._bucket_ids.items()}
        return {id_to_bucket[bid]: wh / w for bid, (wh, w) in per_bucket.items()}

    def summary(self) -> dict[str, dict]:
        """全电站摘要：可用率、有效记录数、是否可评。"""
        result = {}
        for station in self._seen_stations:
            sid = self._station_ids.get(station)
            frac = self.availability_fraction(station)
            result[station] = {
                "ratable": frac is not None,
                "availability": None if frac is None else self.availability(station),
                "valid_records": 0 if sid is None else self._station_valid.get(sid, 0),
                "dedup_slots": 0 if sid is None else self._station_slots.get(sid, 0),
                "groups": 0 if sid is None else self._station_group_count(sid),
                "version": self._version.get(station, 0),
            }
        return result

    def _station_group_count(self, sid: int) -> int:
        sid_hi = sid << (_CAPTURE_BITS + _BUCKET_BITS)
        sid_next = (sid + 1) << (_CAPTURE_BITS + _BUCKET_BITS)
        return sum(1 for key in self._groups if sid_hi <= key < sid_next)

"""未校正对照估算器（揭露抽采偏斜与重传重复包造成的高估）。

* :class:`NaiveMeanEstimator` —— 模拟现场报表：对网关留存观测直接算术平均，
  可选是否去重，全部用定标整数精确求均值，避免对照数字本身引入浮点误差。
"""

from __future__ import annotations

from fractions import Fraction
from math import gcd

from .engine import HEALTH_SCALE
from .exact import parse_rational, parse_scaled, rational_to_decimal


class NaiveMeanEstimator:
    """留存样本算术平均（不做逆概率加权）。

    ``dedupe=False`` 时连重传重复包也一并计入，对应现场最原始的失真报表；
    ``dedupe=True`` 时仅按 (电站, 流水号, 订正号) 去重，但仍不校正抽采偏斜。
    """

    def __init__(self, dedupe: bool = False, decimal_places: int = 30) -> None:
        self.dedupe = dedupe
        self.decimal_places = decimal_places
        self._sum: dict[str, int] = {}
        self._count: dict[str, int] = {}
        self._seen: set[tuple] = set()

    @staticmethod
    def _capture_fraction(text: str) -> tuple[int, int]:
        t = text.strip()
        if t.endswith("%"):
            cn, cd = parse_rational(t[:-1])
            cd *= 100
            g = gcd(abs(cn), cd)
            return cn // g, cd // g
        return parse_rational(t)

    def add(self, row: dict) -> None:
        station = row["station"]
        if self.dedupe:
            key = (station, int(row["seq"]), int(row["correction"]))
            if key in self._seen:
                return
            self._seen.add(key)
        # 与引擎同一合法性口径：非法记录不进均值
        h = parse_scaled(str(row["health"]).strip(), 18)
        if not (0 <= h <= HEALTH_SCALE):
            raise ValueError("健康度越界")
        cn, cd = self._capture_fraction(str(row["capture"]))
        if cn <= 0 or cn > cd:
            raise ValueError("捕获比例非法")
        self._sum[station] = self._sum.get(station, 0) + h
        self._count[station] = self._count.get(station, 0) + 1

    def mean_fraction(self, station: str) -> Fraction | None:
        if station not in self._count:
            return None
        return Fraction(self._sum[station], self._count[station] * HEALTH_SCALE)

    def mean(self, station: str) -> str | None:
        frac = self.mean_fraction(station)
        if frac is None:
            return None
        return rational_to_decimal(
            frac.numerator, frac.denominator, self.decimal_places
        )

    def all_means(self) -> dict[str, str | None]:
        return {s: self.mean(s) for s in sorted(self._count)}

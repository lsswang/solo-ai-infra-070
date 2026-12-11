"""保修索赔台。

吃进引擎校正后的精确可用率与电站版本号，按以下顺序裁决：

1. 版本门控：调用方携带的引擎版本号若落后于当前电站版本（旧快照未同步），
   抛 :class:`StaleVersionError`，不落任何索赔函；
2. 不可评电站（无有效记录）→ ``UNRATABLE``，不立项；
3. 校正可用率回到健康线之上 → ``HEALTHY_EXEMPT``（健康免赔）；
4. 否则若挂电网限电豁免锁 → ``CURTAILMENT_EXEMPT``（限电豁免）；
5. 否则若厂商年度索赔额度已扣光 → ``QUOTA_PENDING``（额度待审）；
6. 其余 → ``CLAIM_FILED``（立项索赔），同时扣减一个厂商额度。

旧索赔函封存永不改动：:class:`ClaimLetter` 为 frozen 数据类，台内只存
元组，且每封函带 sha256 链摘要，前函内容一变后续链即断裂。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .engine import AvailabilityEngine
from .exact import parse_rational, rational_to_decimal


class Decision(str, Enum):
    CLAIM_FILED = "claim_filed"                    # 立项索赔
    HEALTHY_EXEMPT = "healthy_exempt"              # 健康免赔
    CURTAILMENT_EXEMPT = "curtailment_exempt"      # 电网限电豁免
    QUOTA_PENDING = "quota_pending"                # 厂商额度待审
    UNRATABLE = "unratable"                        # 不可评，无法立项


class StaleVersionError(RuntimeError):
    """调用方携带的版本号落后于引擎当前版本（旧快照未同步）。"""


@dataclass(frozen=True, slots=True)
class ClaimLetter:
    """不可变索赔函快照。任何字段都不可在构造后赋值。"""

    letter_id: str
    station: str
    vendor: str
    decision: Decision
    availability: str | None          # 裁决当时的十进制可用率快照
    health_threshold: str
    engine_version: int               # 裁决基于的引擎电站版本
    desk_version: int                 # 索赔台内该电站的函件序号
    curtailment_locked: bool
    vendor_quota_remaining: int
    reason: str
    prior_digest: str
    digest: str
    seq: int                          # 台内全局单调序号

    def to_line(self) -> str:
        """规范 JSON 行，用于归档 / 重新验签。"""
        payload = {
            "letter_id": self.letter_id,
            "station": self.station,
            "vendor": self.vendor,
            "decision": self.decision.value,
            "availability": self.availability,
            "health_threshold": self.health_threshold,
            "engine_version": self.engine_version,
            "desk_version": self.desk_version,
            "curtailment_locked": self.curtailment_locked,
            "vendor_quota_remaining": self.vendor_quota_remaining,
            "reason": self.reason,
            "prior_digest": self.prior_digest,
            "seq": self.seq,
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


@dataclass(slots=True)
class _VendorAccount:
    name: str
    annual_quota: int
    quota_used: int = 0

    @property
    def remaining(self) -> int:
        return self.annual_quota - self.quota_used


class ClaimDesk:
    """索赔裁决台；持有厂商额度账户、豁免锁与封存函件链。"""

    def __init__(
        self,
        engine: AvailabilityEngine,
        health_threshold: str = "0.95",
        decimal_places: int = 30,
    ) -> None:
        self.engine = engine
        tn, td = parse_rational(health_threshold)
        self._threshold = Fraction(tn, td)
        self.threshold_text = rational_to_decimal(tn, td, decimal_places)
        self.decimal_places = decimal_places
        self._vendors: dict[str, _VendorAccount] = {}
        self._station_vendor: dict[str, str] = {}
        self._curtailment: dict[str, bool] = {}
        self._letters: dict[str, list[ClaimLetter]] = {}
        self._tail_digest: dict[str, str] = {}
        self._global_seq = 0

    # ------------------------------------------------------------------ #
    # 台账配置
    # ------------------------------------------------------------------ #
    def register_vendor(self, vendor: str, annual_quota: int) -> None:
        if annual_quota < 0:
            raise ValueError("年度索赔额度不能为负")
        if vendor in self._vendors:
            raise ValueError(f"厂商 {vendor} 已注册")
        self._vendors[vendor] = _VendorAccount(vendor, annual_quota)

    def bind_station(self, station: str, vendor: str) -> None:
        if vendor not in self._vendors:
            raise KeyError(f"厂商 {vendor} 尚未注册")
        self._station_vendor[station] = vendor

    def set_curtailment_lock(self, station: str, locked: bool) -> None:
        """设置 / 解除电网限电豁免锁。"""
        self._curtailment[station] = locked

    def is_curtailment_locked(self, station: str) -> bool:
        return self._curtailment.get(station, False)

    def quota_remaining(self, vendor: str) -> int:
        return self._vendors[vendor].remaining

    # ------------------------------------------------------------------ #
    # 裁决
    # ------------------------------------------------------------------ #
    def evaluate(self, station: str, engine_version: int | None = None) -> ClaimLetter:
        current_version = self.engine.station_version(station)
        if engine_version is None:
            engine_version = current_version
        if engine_version != current_version:
            raise StaleVersionError(
                f"电站 {station} 快照版本 v{engine_version} 已过期，"
                f"当前引擎版本 v{current_version}；请刷新后再裁决"
            )

        vendor = self._station_vendor.get(station, station)
        if vendor not in self._vendors:
            # 未注册厂商按零额度账户处理，避免隐式无限索赔
            self.register_vendor(vendor, 0)
        account = self._vendors[vendor]
        locked = self.is_curtailment_locked(station)

        frac = self.engine.availability_fraction(station)
        if frac is None:
            decision, reason, availability_text = Decision.UNRATABLE, "无有效观测，电站不可评", None
        elif frac >= self._threshold:
            decision, reason = (
                Decision.HEALTHY_EXEMPT,
                f"校正可用率不低于健康线 {self.threshold_text.strip()}",
            )
            availability_text = rational_to_decimal(
                frac.numerator, frac.denominator, self.decimal_places
            )
        elif locked:
            decision, reason = (
                Decision.CURTAILMENT_EXEMPT,
                "低可用率时段挂电网限电豁免锁，免赔",
            )
            availability_text = rational_to_decimal(
                frac.numerator, frac.denominator, self.decimal_places
            )
        elif account.remaining <= 0:
            decision, reason = (
                Decision.QUOTA_PENDING,
                f"厂商 {vendor} 年度索赔额度 {account.annual_quota} 已扣光，待审",
            )
            availability_text = rational_to_decimal(
                frac.numerator, frac.denominator, self.decimal_places
            )
        else:
            account.quota_used += 1
            decision, reason = (
                Decision.CLAIM_FILED,
                f"立项索赔，扣减厂商 {vendor} 年度额度 1 笔",
            )
            availability_text = rational_to_decimal(
                frac.numerator, frac.denominator, self.decimal_places
            )

        return self._seal(
            station=station,
            vendor=vendor,
            decision=decision,
            availability_text=availability_text,
            engine_version=engine_version,
            locked=locked,
            quota_remaining=account.remaining,
            reason=reason,
        )

    def _seal(self, **kw) -> ClaimLetter:
        station = kw["station"]
        history = self._letters.setdefault(station, [])
        desk_version = len(history) + 1
        prior = self._tail_digest.get(station, "")
        self._global_seq += 1
        letter_id = f"{station}-L{desk_version:04d}"
        partial = ClaimLetter(
            letter_id=letter_id,
            station=station,
            vendor=kw["vendor"],
            decision=kw["decision"],
            availability=kw["availability_text"],
            health_threshold=self.threshold_text,
            engine_version=kw["engine_version"],
            desk_version=desk_version,
            curtailment_locked=kw["locked"],
            vendor_quota_remaining=kw["quota_remaining"],
            reason=kw["reason"],
            prior_digest=prior,
            digest="",
            seq=self._global_seq,
        )
        digest = hashlib.sha256((prior + "|" + partial.to_line()).encode("utf-8")).hexdigest()
        sealed = ClaimLetter(
            letter_id=partial.letter_id,
            station=partial.station,
            vendor=partial.vendor,
            decision=partial.decision,
            availability=partial.availability,
            health_threshold=partial.health_threshold,
            engine_version=partial.engine_version,
            desk_version=partial.desk_version,
            curtailment_locked=partial.curtailment_locked,
            vendor_quota_remaining=partial.vendor_quota_remaining,
            reason=partial.reason,
            prior_digest=partial.prior_digest,
            digest=digest,
            seq=partial.seq,
        )
        history.append(sealed)
        self._tail_digest[station] = digest
        return sealed

    # ------------------------------------------------------------------ #
    # 只读查询 / 验签
    # ------------------------------------------------------------------ #
    def letters(self, station: str) -> tuple[ClaimLetter, ...]:
        """返回封存函件元组（只读副本）。"""
        return tuple(self._letters.get(station, ()))

    def verify_chain(self, station: str) -> bool:
        """重算链摘要，任何旧函被改动都会验签失败。"""
        prior = ""
        for letter in self._letters.get(station, ()):
            expect = hashlib.sha256(
                (prior + "|" + letter.to_line()).encode("utf-8")
            ).hexdigest()
            if expect != letter.digest or letter.prior_digest != prior:
                return False
            prior = letter.digest
        return True

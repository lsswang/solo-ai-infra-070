"""光伏电站可用率引擎与保修索赔台。

模块划分：
- exact:   十进制/有理数精确解析与高精标尺格式化
- engine:  去重 + 逆概率加权（IPW）可用率引擎
- naive:   未校正/未去重对照估算器（用于揭露高估）
- claims:  保修索赔台（豁免锁、厂商额度、不可变索赔函）
- parser:  遥测 CSV 流式解析
- synth:   带重包/旧版载荷的合成数据生成器
"""

from .engine import AvailabilityEngine, HEALTH_SCALE
from .exact import parse_rational, parse_scaled, rational_to_decimal
from .claims import ClaimDesk, ClaimLetter, Decision, StaleVersionError

__all__ = [
    "AvailabilityEngine",
    "HEALTH_SCALE",
    "parse_rational",
    "parse_scaled",
    "rational_to_decimal",
    "ClaimDesk",
    "ClaimLetter",
    "Decision",
    "StaleVersionError",
]

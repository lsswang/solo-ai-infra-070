"""精确十进制 / 有理数工具。

所有读数先经 :func:`parse_rational` 变成约分整数对 ``(num, den)``，
全程不经过 binary float，从而：

* 0.1 这类十进制小数被精确保留；
* 比例等比缩放、单位换算（如 0.5 与 50%）归约为同一有理数；
* 最终按十进制高精标尺（long division）输出，half-up 定长小数。
"""

from __future__ import annotations

from math import gcd

_NAN_INF = {"nan", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"}


def parse_rational(text: str) -> tuple[int, int]:
    """把十进制字符串精确解析为约分有理数 ``(num, den)``，恒有 ``den > 0``。

    支持普通小数、整数与科学计数法（如 ``"1.5e-2"``）；
    NaN / Infinity / 非法字符一律抛 :class:`ValueError`。
    """
    if not isinstance(text, str):
        raise ValueError(f"期望字符串，收到 {type(text)!r}")
    t = text.strip()
    if not t or t.lower() in _NAN_INF:
        raise ValueError(f"非法读数: {text!r}")

    sign = 1
    if t[0] in "+-":
        if t[0] == "-":
            sign = -1
        t = t[1:]
    if not t:
        raise ValueError(f"非法读数: {text!r}")

    low = t.lower()
    exponent = 0
    if "e" in low:
        mantissa, exp_text = low.split("e", 1)
        if not exp_text or any(c not in "0123456789+-" for c in exp_text):
            raise ValueError(f"非法指数: {text!r}")
        exponent = int(exp_text)
        low = mantissa

    if "." in low:
        int_part, frac_part = low.split(".", 1)
        if not int_part:
            int_part = "0"
    else:
        int_part, frac_part = low, ""

    if not int_part.isdigit() or (frac_part and not frac_part.isdigit()):
        raise ValueError(f"非法读数: {text!r}")

    digits = (int_part + frac_part).lstrip("0") or "0"
    power = exponent - len(frac_part)
    numerator = int(digits)
    if power >= 0:
        numerator *= 10**power
        denominator = 1
    else:
        denominator = 10 ** (-power)

    numerator *= sign
    g = gcd(abs(numerator), denominator)
    return numerator // g, denominator // g


def parse_scaled(text: str, scale: int) -> int:
    """把十进制读数精确换算为 ``value * 10**scale`` 的定标整数。

    若小数位超过 ``scale`` 且存在非零尾差（精度损失），抛 :class:`ValueError`。
    """
    num, den = parse_rational(text)
    scaled, remainder = divmod(num * 10**scale, den)
    if remainder:
        raise ValueError(f"读数 {text!r} 在 scale=10^{scale} 下存在精度损失")
    return scaled


def rational_to_decimal(numerator: int, denominator: int, places: int = 30) -> str:
    """有理数转定长十进制字符串，long division + half-up 舍入。

    不使用 float；除不尽时在第 ``places`` 位小数后四舍五入，
    除尽时尾部补零，保证同标尺下字符串可直接逐位比对。
    """
    if denominator <= 0:
        raise ValueError("分母必须为正")
    if places < 0:
        raise ValueError("places 不能为负")

    sign = "-" if numerator < 0 else ""
    numerator = abs(numerator)
    whole, remainder = divmod(numerator, denominator)

    digits: list[int] = []
    for _ in range(places):
        remainder *= 10
        digit, remainder = divmod(remainder, denominator)
        digits.append(digit)

    # 多探一位用于 half-up 舍入
    remainder *= 10
    guard, _ = divmod(remainder, denominator)
    if guard >= 5:
        carry = 1
        for i in range(places - 1, -1, -1):
            value = digits[i] + carry
            if value == 10:
                digits[i] = 0
                carry = 1
            else:
                digits[i] = value
                carry = 0
                break
        if carry:
            whole += 1

    if places == 0:
        return f"{sign}{whole}"
    return f"{sign}{whole}." + "".join(str(d) for d in digits)

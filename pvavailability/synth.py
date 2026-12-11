"""带偏斜与噪声的合成遥测生成器（确定性可复现）。

模拟现场结构：
* 辐照档 ``L1..L5``（L1 阴雨低辐照、L5 晴）；低辐照档网关捕获比例显著偏低，
  且故障多发、真实健康度更差 —— 制造抽采偏斜；
* 重传重复包（同 (station, seq, correction) 再来一次）；
* 晚到订正（同 seq 更大 correction，修正健康度/捕获比例）；
* 旧版载荷（同 seq 更小 correction，应被丢弃）；
* 非法捕获比例 / 越界健康度（应被剔除，含一个全站非法的电站 → 不可评）。

去重确定性约定：每条基础流水号至多绑定一种碰撞包（重传 / 订正 / 旧版互斥），
且重传包与原包逐字段相同、旧版包 correction 严格更小、订正包严格更大，
因此无论到达顺序如何，引擎终态唯一 —— 支撑乱序与拆批等价性验收。

两种入口：
* :func:`generate` —— 物化列表，供功能测试与重排/拆块验证（小规模使用）；
* :func:`generate_stream` —— 环形缓冲流式产出，不驻留全量行，供 19 万级
  性能与内存验收，贴合网关重传时序。
"""

from __future__ import annotations

import random
from collections import deque

# 辐照档 -> (捕获比例 p, 该档真实健康度基准)
BUCKET_PROFILE = {
    "L1": (0.12, 0.70),   # 阴雨：低捕获、低健康，故障多发
    "L2": (0.30, 0.78),
    "L3": (0.55, 0.88),
    "L4": (0.80, 0.96),
    "L5": (0.98, 0.995),  # 晴：近乎全采、高健康
}
BUCKETS = tuple(BUCKET_PROFILE)


def _decimal4(rng: random.Random, lo: float, hi: float) -> str:
    """生成四位小数字符串，全程十进制文本，不产生二进制浮点尾差。"""
    value = rng.randint(round(lo * 10000), round(hi * 10000)) / 10000
    return f"{value:.4f}"


def _make_row(rng: random.Random, station: str, seq: int, correction: int,
              force_health: tuple[float, float] | None = None) -> dict:
    bucket = rng.choice(BUCKETS)
    p, base_health = BUCKET_PROFILE[bucket]
    capture = _decimal4(rng, max(0.02, p - 0.03), min(1.0, p + 0.02))
    if force_health is not None:
        health = _decimal4(rng, *force_health)
    else:
        health = _decimal4(rng, max(0.0, base_health - 0.05),
                           min(1.0, base_health + 0.01))
    return {
        "seq": str(seq),
        "correction": str(correction),
        "station": station,
        "bucket": bucket,
        "capture": capture,
        "health": health,
    }


# 默认 19 万级口径
DEFAULT_N_STATIONS = 12
DEFAULT_RECORDS_PER_STATION = 13_500   # 唯一有效记录 162,000
DEFAULT_DUPLICATES = 17_000
DEFAULT_CORRECTIONS = 5_000
DEFAULT_STALE = 5_000
DEFAULT_INVALID = 1_200


def _collision_plan(rng: random.Random, total: int, duplicates: int,
                    corrections: int, stale: int) -> dict[int, str]:
    """把重传/订正/旧版预算分配到互不重叠的基础流水号上。"""
    need = duplicates + corrections + stale
    if need > total:
        raise ValueError("碰撞包总量超过基础记录数，无法保证去重确定性")
    chosen = rng.sample(range(total), need)
    rng.shuffle(chosen)
    plan: dict[int, str] = {}
    cursor = 0
    for kind, budget in (
        ("dup", duplicates),
        ("corr", corrections),
        ("stale", stale),
    ):
        for idx in chosen[cursor:cursor + budget]:
            plan[idx] = kind
        cursor += budget
    return plan


def generate_stream(
    n_stations: int = DEFAULT_N_STATIONS,
    records_per_station: int = DEFAULT_RECORDS_PER_STATION,
    duplicates: int = DEFAULT_DUPLICATES,
    corrections: int = DEFAULT_CORRECTIONS,
    stale: int = DEFAULT_STALE,
    invalid: int = DEFAULT_INVALID,
    seed: int = 20261211,
    ring_size: int = 1_000,
):
    """流式产出遥测行字典（生成器），内存占用仅与环形窗口大小相关。

    总发包数 = 唯一有效记录 + 重传 + 订正 + 旧版 + 非法（含全站非法电站 50 笔）。
    被引用的基础行必先于其碰撞包产出，但碰撞包在窗口内随机选取，覆盖乱序。
    """
    rng = random.Random(seed)
    stations = [f"PV-{i:03d}" for i in range(1, n_stations + 1)]
    corrected_stations = set(stations[: max(1, n_stations // 3)])
    total_base = n_stations * records_per_station
    plan = _collision_plan(rng, total_base, duplicates, corrections, stale)
    invalid_at = set(rng.sample(range(total_base), min(invalid, total_base)))

    ring: deque[dict] = deque(maxlen=ring_size)
    global_index = 0
    for station in stations:
        # 非法记录使用独立号段（基础号段的 10 倍起），绝不与合法/订正流水号撞号
        invalid_seq = records_per_station * 10 + 1
        for seq in range(1, records_per_station + 1):
            base = _make_row(rng, station, seq, 1)
            yield base
            ring.append(base)

            idx = global_index
            global_index += 1
            if idx in invalid_at:
                bad = _make_row(rng, station, invalid_seq, 1)
                invalid_seq += 1
                kind = idx % 3
                if kind == 0:
                    bad["capture"] = "0.0000"
                elif kind == 1:
                    bad["capture"] = "1.2500"
                else:
                    bad["health"] = "1.0800"
                yield bad

            collision = plan.get(idx)
            if collision is None:
                continue
            if collision == "dup":
                # 与原包逐字段相同的重传包
                yield dict(base)
            elif collision == "corr":
                lift = (0.96, 1.0) if station in corrected_stations else None
                yield _make_row(rng, station, seq, 2, force_health=lift)
            else:  # stale：严格更旧版本，任何顺序下都必须被丢弃
                old_row = _make_row(rng, station, seq, 0,
                                    force_health=(0.10, 0.40))
                yield old_row

    # 全站非法电站 → 不可评
    for i in range(50):
        yield {
            "seq": str(i + 1),
            "correction": "1",
            "station": "PV-DEAD",
            "bucket": rng.choice(BUCKETS),
            "capture": "0.0000",
            "health": _decimal4(rng, 0.5, 0.9),
        }


def generate(
    n_stations: int = 4,
    records_per_station: int = 400,
    duplicates: int = 500,
    stale: int = 200,
    invalid: int = 80,
    seed: int = 20261211,
    include_dead_station: bool = True,
) -> list[dict]:
    """物化遥测行列表（小规模功能测试用），含乱序洗牌。

    ``stale`` 同时生成等量的晚到订正与旧版载荷（两种碰撞各占一半预算）。
    """
    rng = random.Random(seed)
    stations = [f"PV-{i:03d}" for i in range(1, n_stations + 1)]
    rows: list[dict] = []
    total_base = n_stations * records_per_station
    correction_budget = stale
    stale_budget = stale
    plan = _collision_plan(rng, total_base, duplicates, correction_budget, stale_budget)
    invalid_at = set(rng.sample(range(total_base), min(invalid, total_base)))
    corrected_stations = set(stations[: max(1, n_stations // 3)])

    base_by_idx: dict[int, dict] = {}
    global_index = 0
    for station in stations:
        for seq in range(1, records_per_station + 1):
            r = _make_row(rng, station, seq, 1)
            rows.append(r)
            base_by_idx[global_index] = r
            idx = global_index
            global_index += 1

            if idx in invalid_at:
                bad = _make_row(rng, station, total_base + idx + 1, 1)
                kind = idx % 3
                if kind == 0:
                    bad["capture"] = "0.0000"
                elif kind == 1:
                    bad["capture"] = "1.2500"
                else:
                    bad["health"] = "1.0800"
                rows.append(bad)

            collision = plan.get(idx)
            if collision == "dup":
                rows.append(dict(r))
            elif collision == "corr":
                lift = (0.96, 1.0) if station in corrected_stations else None
                rows.append(_make_row(rng, station, seq, 2, force_health=lift))
            elif collision == "stale":
                rows.append(_make_row(rng, station, seq, 0,
                                      force_health=(0.10, 0.40)))

    if include_dead_station:
        for i in range(50):
            rows.append({
                "seq": str(i + 1), "correction": "1", "station": "PV-DEAD",
                "bucket": rng.choice(BUCKETS), "capture": "0.0000",
                "health": _decimal4(rng, 0.5, 0.9),
            })

    rng.shuffle(rows)
    return rows


def resample_batches(rows: list[dict], n_batches: int, rng_seed: int = 7) -> list[list[dict]]:
    """把同一批行切成乱序分块，用于重排 / 拆块等价性验收。"""
    rng = random.Random(rng_seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    size = (len(shuffled) + n_batches - 1) // n_batches
    return [shuffled[i:i + size] for i in range(0, len(shuffled), size)]

"""紧凑开放寻址哈希表（工程内部使用）。

只支持 ``(station_id, seq) -> slot_index`` 的整数复合键去重，
用两个定长 ``array('i')`` 承载键与值、线性探测，空槽标记为 -1。
相比 Python 内置 dict（每个条目约 60~70 字节），每槽位仅 8 字节，
19 万槽位可节省约 10 MB 峰值内存，且查找仍是 O(1) 摊还。
"""

from __future__ import annotations

from array import array

_EMPTY = -1
_DEFAULT_CAPACITY = 1024


class OpenAddressIndex:
    """复合整数键 -> 槽位下标的开放寻址索引。"""

    __slots__ = ("_keys", "_values", "_size", "_mask", "_used")

    def __init__(self) -> None:
        capacity = _DEFAULT_CAPACITY
        self._keys = array("q", [_EMPTY]) * capacity
        self._values = array("i", [_EMPTY]) * capacity
        self._mask = capacity - 1
        self._used = 0

    def __len__(self) -> int:
        return self._used

    @staticmethod
    def _make_key(station_id: int, seq: int) -> int:
        # station_id 占高位、seq 占低位；二者均为非负整数
        return (station_id << 40) ^ seq

    @staticmethod
    def _hash(key: int) -> int:
        # 雪崩混合，降低连续流水号聚簇
        key = (key ^ (key >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
        key = (key ^ (key >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
        return key ^ (key >> 31)

    def _probe(self, key: int) -> int:
        pos = self._hash(key) & self._mask
        keys = self._keys
        while True:
            existing = keys[pos]
            if existing == _EMPTY or existing == key:
                return pos
            pos = (pos + 1) & self._mask

    def get(self, station_id: int, seq: int) -> int:
        """返回槽位下标；不存在返回 -1。"""
        key = self._make_key(station_id, seq)
        pos = self._probe(key)
        return self._values[pos]

    def put(self, station_id: int, seq: int, slot_index: int) -> None:
        """插入新键；键已存在时调用方应先 :meth:`get` 判断（本方法不覆盖）。"""
        key = self._make_key(station_id, seq)
        pos = self._probe(key)
        if self._keys[pos] == _EMPTY:
            self._keys[pos] = key
            self._values[pos] = slot_index
            self._used += 1
            if self._used * 10 >= len(self._keys) * 7:  # 负载因子 >= 0.7
                self._rehash(len(self._keys) * 2)

    def _rehash(self, new_capacity: int) -> None:
        old_keys, old_values = self._keys, self._values
        self._keys = array("q", [_EMPTY]) * new_capacity
        self._values = array("i", [_EMPTY]) * new_capacity
        self._mask = new_capacity - 1
        for pos, key in enumerate(old_keys):
            if key == _EMPTY:
                continue
            new_pos = self._probe(key)
            self._keys[new_pos] = key
            self._values[new_pos] = old_values[pos]

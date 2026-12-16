"""Dense integer indices for node IDs.

Index order is natural ID order, so it depends only on the set of IDs and never
on insertion order or string hashing. Graph algorithms work on the indices;
strings appear again only when a result is reported.
"""

from collections.abc import Iterable

from ..ordering import natural_sort_key


class IdIndex:
    """Two-way map between node IDs and ``0..n-1`` in natural order."""

    __slots__ = ("_index", "ids")

    def __init__(self, ids: Iterable[str]) -> None:
        self.ids: tuple[str, ...] = tuple(sorted(ids, key=natural_sort_key))
        self._index = {node_id: index for index, node_id in enumerate(self.ids)}
        if len(self._index) != len(self.ids):
            raise ValueError("node identifiers must be unique")

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._index

    def index_of(self, node_id: str) -> int:
        return self._index[node_id]

    def id_of(self, index: int) -> str:
        return self.ids[index]

    def as_dict(self) -> dict[str, int]:
        return dict(self._index)

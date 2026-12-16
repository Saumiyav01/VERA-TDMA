"""Incremental checks for changes to a valid coloring.

Only the nodes that change and their neighbors are looked at, so nothing here
costs more than the degrees involved. Every function assumes the coloring was
valid before the change.
"""

from collections.abc import Collection, Sequence

from .indexed_graph import ConflictModel


def swap_is_valid(
    model: ConflictModel,
    colors: Sequence[int],
    component: Collection[int],
    first: int,
    second: int,
) -> bool:
    """Whether exchanging two colors inside ``component`` keeps the coloring valid.

    ``component`` must support fast membership tests and contain only nodes
    colored ``first`` or ``second``. A neighbor inside it swaps too and stays
    different; one outside must not already have the node's new color.
    """
    for v in component:
        new_color = second if colors[v] == first else first
        for neighbor in model.neighbors(v):
            if colors[neighbor] == new_color and neighbor not in component:
                return False
    return True


class BlockedNodes:
    """Finds swaps that could make a color class removable, without trying them.

    A class can be removed exactly when each of its nodes has some other color
    free (nodes of one class never conflict, so their moves are independent).
    A node with no free color is *blocked*, and a class with a blocked node
    cannot be removed. A swap therefore only helps if it unblocks, or moves out,
    every blocked node of some class.
    """

    def __init__(self, model: ConflictModel, colors: Sequence[int]) -> None:
        used = sorted(set(colors))
        self.neighbors_by_color: list[dict[int, list[int]]] = []
        self._blocked: dict[int, list[int]] = {color: [] for color in used}
        for v, color in enumerate(colors):
            by_color: dict[int, list[int]] = {}
            for neighbor in model.neighbors(v):
                by_color.setdefault(colors[neighbor], []).append(neighbor)
            self.neighbors_by_color.append(by_color)
            if len(by_color) == len(used) - 1:
                self._blocked[color].append(v)

    def swap_may_help(self, component: Collection[int], first: int, second: int) -> bool:
        """``False`` only if no class is removable after swapping ``component``."""
        for color, nodes in self._blocked.items():
            if color not in (first, second):
                if all(self._unblocks(v, component, first, second) for v in nodes):
                    return True
            else:
                # A swap never changes whether a node of these two classes is
                # blocked, only which of the two classes it belongs to.
                other = second if color == first else first
                if all(v in component for v in nodes) and not any(
                    v in component for v in self._blocked[other]
                ):
                    return True
        return False

    def _unblocks(
        self, v: int, component: Collection[int], first: int, second: int
    ) -> bool:
        """Whether ``v`` loses its last neighbor of one color and gains none of it."""
        by_color = self.neighbors_by_color[v]
        in_first = [neighbor in component for neighbor in by_color[first]]
        in_second = [neighbor in component for neighbor in by_color[second]]
        return (all(in_first) and not any(in_second)) or (
            all(in_second) and not any(in_first)
        )

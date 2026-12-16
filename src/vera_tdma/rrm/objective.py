"""The cost a solver minimizes, in integer milli 20 MHz-equivalent airtime.

    J = sum of interference losses - width reward + churn      (lower is better)

This is the solver's own model. It equals the verifier's exact cost except for
radios that cannot puncture: there any secondary hit costs ``W - 1`` subchannels,
the worst case, where the verifier finds the real fallback block. The model can
therefore be too cautious, but it never underestimates interference. Reported
costs always come from ``verify.rrm_verifier``.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .interference import (
    DEFAULT_PATH_LOSS,
    InterferenceGraph,
    PathLossModel,
    build_interference,
)
from .model import ChannelOption, Radio, RrmWeights, SitePlan, WidthMhz

__all__ = ["SCALE", "RrmObjectiveModel", "RrmWeights", "width_reward_milli"]

SCALE = 1000  # every coefficient is in thousandths


@lru_cache(maxsize=4096)
def width_reward_milli(beta_milli: int, active_subchannels: int) -> int:
    """``beta * log2(active subchannels)``, to the nearest milli.

    Punctured subchannels earn nothing, so puncturing only pays where it avoids
    interference. With ``beta`` 1000, 80 MHz earns 2000, and 1585 once punctured.
    """
    return round(beta_milli * math.log2(active_subchannels))


@dataclass(frozen=True)
class RrmObjectiveModel:
    """Integer coefficients of one site, ready for a solver."""

    radios: Mapping[str, Radio]
    weights: RrmWeights
    interference: InterferenceGraph

    @classmethod
    def build(
        cls, site: SitePlan, weights: RrmWeights, model: PathLossModel = DEFAULT_PATH_LOSS
    ) -> "RrmObjectiveModel":
        return cls(
            radios={radio.radio_id: radio for radio in site.radios},
            weights=weights,
            interference=build_interference(site, model),
        )

    def __post_init__(self) -> None:
        # Minimization is exact only if no interference is ever rewarded.
        for (source, victim), weight in self.interference.weights.items():
            if min(*weight.primary_milli.values(), weight.secondary_milli) < 0:
                raise ValueError(f"negative interference coefficient {source!r} -> {victim!r}")

    def a_pri_milli(self, source: str, victim: str, source_width_mhz: WidthMhz) -> int:
        """Loss per subchannel of the victim when its primary is hit."""
        return self.interference.primary_milli(source, victim, source_width_mhz)

    def a_sec_milli(self, source: str, victim: str) -> int:
        """Loss per lost secondary subchannel of the victim."""
        return self.interference.secondary_milli(source, victim)

    def pair_milli(
        self, source: str, source_option: ChannelOption, victim: str, victim_option: ChannelOption
    ) -> int:
        """Loss that ``source`` causes ``victim``, one direction only."""
        weight = self.interference.weights.get((source, victim))
        if weight is None or source_option.band != victim_option.band:
            return 0
        used = victim_option.subchannels - victim_option.punctured
        overlap = len(used & (source_option.subchannels - source_option.punctured))
        primary_hit = (
            victim_option.primary in source_option.subchannels
            and victim_option.primary not in source_option.punctured
        )
        secondary_hits = overlap - primary_hit
        if not self.radios[victim].can_puncture:
            secondary_hits = len(used) - 1 if secondary_hits else 0
        return (
            primary_hit * len(used) * weight.primary_milli[source_option.width_mhz]
            + secondary_hits * weight.secondary_milli
        )

    def option_milli(self, radio_id: str, option: ChannelOption) -> int:
        """Cost of one radio's choice alone: churn minus width reward."""
        live = self.radios[radio_id].live_option
        moved = live is not None and option.sort_key != live.sort_key
        active = len(option.subchannels) - len(option.punctured)
        reward = width_reward_milli(self.weights.beta_milli[option.band], active)
        return moved * self.weights.lambda_v_milli - reward

    def cost_milli(self, assignment: Mapping[str, ChannelOption]) -> int:
        """Total cost of a complete assignment."""
        return sum(
            self.option_milli(radio_id, assignment[radio_id]) for radio_id in self.radios
        ) + sum(
            self.pair_milli(source, assignment[source], victim, assignment[victim])
            for source, victim in self.interference.weights
        )

    def metadata(self) -> dict[str, Any]:
        """Scales, weights and model parameters, in the form the manifest accepts."""
        return {
            "scale": SCALE,
            "unit": "20 MHz-equivalent airtime",
            "weights": self.weights.to_dict(),
            "weights_calibrated": False,
            "width_reward": "round(beta_milli * log2(active 20 MHz subchannels))",
            "interference": self.interference.metadata(),
        }

"""Stronger slow-loop actions for the diagnostic of why M4' gained little (findings F-32, F-35; P-065).

The frozen rule directive (config 9) only multiplies the Emergency energy allowance by gamma_Emg for ttl slots. The
variants below add actions that also take resources from the lower classes. They are active only in slots where a
non-default directive is in force; with the default directive `StrongM2.act` is bit-identical to `ResidualM2.act`.

  S1  gamma_Emg 2.0, ttl 5, Normal (class 2) pacing factor multiplied by NORMAL_SCALE = 0.25 (`StrongM2`).
  S2  gamma_Emg 2.0, ttl 5, one reserved subcarrier for Emergency (existing field, RuleArbiterV2(2.0, 1, 5)).
  S3  S1 and S2 together.

`residual_m2.py` and `m4.py` are frozen and are not edited: the subclass wraps `act` to read the directive in force and
clears it in a `finally`, so nothing survives to the next call.
"""

from __future__ import annotations

from uavmec.agents.residual_m2 import DEFAULT_DIRECTIVE_V2, ResidualM2, RuleArbiterV2
from uavmec.baselines.policies import _class_of

NORMAL_SCALE = 0.25
GAMMA, TTL = 2.0, 5  # config 9 of M4_RULE_GRID is (2.0, 0, 5)
# variant -> (gamma, reserved subcarriers r, ttl, Normal pacing scale)
VARIANTS = {"S1": (GAMMA, 0, TTL, NORMAL_SCALE), "S2": (GAMMA, 1, TTL, 1.0), "S3": (GAMMA, 1, TTL, NORMAL_SCALE)}


def directive_in_force(directive) -> bool:
    """True iff the directive is not the default one (the slow loop has acted and its ttl has not run out)."""
    return directive is not None and directive != DEFAULT_DIRECTIVE_V2


class StrongM2(ResidualM2):
    """ResidualM2 whose Normal-class pacing factor is multiplied by `normal_scale` while a directive is in force."""

    def __init__(self, margin: float = 2.0, pacing: float = 3.0, s: float = 2.0, normal_scale: float = 1.0):
        if not 0.0 < float(normal_scale) <= 1.0:
            raise ValueError("need 0 < normal_scale <= 1")
        super().__init__(margin, pacing, s)
        self.normal_scale = float(normal_scale)
        self._strong = False
        self.name = f"StrongM2(m={self.margin:g},k={self.pacing:g},s={self.s:g},n={self.normal_scale:g})"

    def _factor(self, env, n: int) -> float:
        f = super()._factor(env, n)
        return f * self.normal_scale if self._strong and _class_of(env, n) == 2 else f

    def act(self, env, obs, rng, residual=None, directive=None):
        self._strong = directive_in_force(directive)
        try:
            return super().act(env, obs, rng, residual=residual, directive=directive)
        finally:
            self._strong = False  # no leak to the next slot


def arm_parts(variant: str):
    """(RuleArbiterV2, normal_scale) of S1, S2 or S3."""
    g, r, ttl, scale = VARIANTS[variant]
    return RuleArbiterV2(g, r, ttl), scale


def strengthen(actor, normal_scale: float):
    """Replace the policy of a PDResMAPPO learner by StrongM2 with the same margin, pacing and s."""
    p = actor.policy
    actor.policy = StrongM2(p.margin, p.pacing, p.s, normal_scale)
    return actor

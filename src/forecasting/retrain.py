"""Retraining policy: validate a challenger against the champion, promote or keep, else fall back.

Policy (all thresholds in config.yaml -> retrain):

1. If the data-quality gate fails                                 -> FALLBACK (serve SeasonalNaive)
2. If the challenger beats the champion on WAPE on the most recent
   window AND its |bias| is within the limit                       -> PROMOTE challenger to @champion
3. Otherwise                                                       -> KEEP the current champion
4. Whatever we would serve must beat SeasonalNaive on that window;
   if it does not (e.g. both models are worse than the baseline)   -> FALLBACK
5. Any exception in the pipeline                                    -> FALLBACK (reason logged)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PROMOTE, KEEP, FALLBACK = "promote", "keep_champion", "fallback"


@dataclass
class Decision:
    """What the retraining job decided, and why."""

    action: str
    reason: str
    served_model: str  # "challenger" | "champion" | "SeasonalNaive"


def decide(
    champion: dict[str, float] | None,
    challenger: dict[str, float] | None,
    snaive: dict[str, float],
    dq_passed: bool,
    cfg: dict[str, Any],
) -> Decision:
    """Pure decision function (easy to unit-test). Metrics dicts hold WAPE and Bias in %."""
    rc = cfg["retrain"]
    bias_limit = rc["bias_limit"] * 100
    if not dq_passed:
        return Decision(FALLBACK, "data-quality gate failed on the latest data", "SeasonalNaive")
    if champion is None and challenger is None:
        return Decision(FALLBACK, "neither champion nor challenger produced a forecast", "SeasonalNaive")

    chall_ok_bias = challenger is not None and abs(challenger["Bias"]) <= bias_limit
    better = challenger is not None and (champion is None or challenger["WAPE"] < champion["WAPE"] * (1 - rc["min_improvement"]))

    if better and chall_ok_bias:
        action, served, chosen = PROMOTE, "challenger", challenger
        reason = (
            f"challenger WAPE {challenger['WAPE']:.2f}% < champion "
            f"{champion['WAPE'] if champion else float('nan'):.2f}% and |bias| {abs(challenger['Bias']):.2f}% <= {bias_limit:.0f}%"
        )
    elif champion is not None:
        action, served, chosen = KEEP, "champion", champion
        if challenger is None:
            reason = "challenger failed to train; keeping champion"
        elif not better:
            reason = f"challenger WAPE {challenger['WAPE']:.2f}% not better than champion {champion['WAPE']:.2f}%"
        else:
            reason = f"challenger is more accurate but |bias| {abs(challenger['Bias']):.2f}% exceeds {bias_limit:.0f}%"
    else:
        return Decision(FALLBACK, "no champion and challenger bias outside limits", "SeasonalNaive")

    if chosen["WAPE"] >= snaive["WAPE"]:
        return Decision(
            FALLBACK, f"{served} WAPE {chosen['WAPE']:.2f}% does not beat SeasonalNaive {snaive['WAPE']:.2f}% ({reason})", "SeasonalNaive"
        )
    return Decision(action, reason, served)

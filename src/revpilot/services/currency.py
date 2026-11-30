"""Planning currencies and FX conversion.

Datasets keep their original currency (Olist in BRL, X Education in INR, Telco and the demo in
USD). Users can plan in another currency; amounts are then converted with an FX rate that is
an *assumption*: it defaults to a reference rate but the user can edit it, and every converted
value is labelled as converted, never as an actual historical figure.

Reference rates are units of each currency per 1 USD (ECB reference rates published on
REFERENCE_DATE). They are not fetched live, so they go stale; the UI shows the date.
"""

from dataclasses import dataclass
from typing import Any

REFERENCE_DATE = "2026-11-27"
REFERENCE_SOURCE = "European Central Bank reference rates (via frankfurter.dev)"

# Units per 1 USD.
USD_RATES: dict[str, float] = {
    "USD": 1.0,
    "INR": 93.0,
    "BRL": 5.4984,
    "EUR": 0.91266,
    "GBP": 0.76211,
    "AUD": 1.4996,
    "CAD": 1.4245,
    "SGD": 1.2898,
}
NAMES = {
    "USD": "US dollar",
    "INR": "Indian rupee",
    "BRL": "Brazilian real",
    "EUR": "Euro",
    "GBP": "British pound",
    "AUD": "Australian dollar",
    "CAD": "Canadian dollar",
    "SGD": "Singapore dollar",
}
SUPPORTED = tuple(USD_RATES)


class CurrencyError(ValueError):
    pass


def _check(code: str) -> str:
    code = code.upper()
    if code not in USD_RATES:
        raise CurrencyError(f"Unsupported currency '{code}'. Supported: {', '.join(SUPPORTED)}")
    return code


def reference_rate(source: str, target: str) -> float:
    """Units of `target` per 1 unit of `source`, from the reference table."""
    source, target = _check(source), _check(target)
    return USD_RATES[target] / USD_RATES[source]


@dataclass(frozen=True)
class FX:
    """Conversion from a dataset's currency into the planning currency."""

    source: str  # dataset currency
    target: str  # planning currency
    rate: float  # target units per 1 source unit
    is_reference: bool  # False when the user typed their own rate

    @classmethod
    def build(cls, source: str, target: str | None, rate: float | None = None) -> "FX":
        source = _check(source)
        target = _check(target or source)
        if source == target:
            return cls(source, target, 1.0, True)
        if rate is not None:
            if not 0 < rate < 1e6:
                raise CurrencyError("FX rate must be positive")
            reference = reference_rate(source, target)
            # The UI sends the reference rate rounded, so compare with a small tolerance.
            return cls(source, target, float(rate), abs(rate - reference) <= 1e-5 * reference)
        return cls(source, target, reference_rate(source, target), True)

    @property
    def converts(self) -> bool:
        return self.source != self.target

    def to_plan(self, amount: float | None) -> float | None:
        return None if amount is None else amount * self.rate

    def to_source(self, amount: float | None) -> float | None:
        return None if amount is None else amount / self.rate

    def describe(self) -> dict[str, Any]:
        return {
            "dataset_currency": self.source,
            "planning_currency": self.target,
            "rate": round(self.rate, 6),
            "converted": self.converts,
            "rate_source": "none needed"
            if not self.converts
            else (
                f"{REFERENCE_SOURCE}, {REFERENCE_DATE}" if self.is_reference else "entered by you"
            ),
            "provenance": "assumption" if self.converts else "actual",
            "label": f"1 {self.source} = {self.rate:,.4f} {self.target}"
            if self.converts
            else f"No conversion: planning in {self.source}",
        }


def rates_table(base: str = "USD") -> dict[str, Any]:
    base = _check(base)
    return {
        "base": base,
        "date": REFERENCE_DATE,
        "source": REFERENCE_SOURCE,
        "provenance": "assumption",
        "note": "Reference rates, not live. Edit the rate if you plan at a different one.",
        "currencies": [
            {"code": c, "name": NAMES[c], "rate": round(reference_rate(base, c), 6)}
            for c in SUPPORTED
        ],
    }

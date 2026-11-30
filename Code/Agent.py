"""One customer's shared inputs and six independent balance-target outcomes.

``sensitivity`` is lambda, ``risk_aversion`` is gamma. The category mean is
empirical initial wealth across both arms, fixed throughout the sample.
"""

import math
from numbers import Real
from sys import float_info

from data import sentiment_signals_from_mean


def finite_real(value, name, *, positive=False, unit_interval=False):
    """Validate public numerical inputs, rejecting booleans and numeric strings."""
    # Stored state and numerical kernels mostly produce exact Python floats.
    # Keep the general Real protocol (and bool rejection) for all other types.
    if type(value) is not float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite real number.")
        value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    if positive and value <= 0:
        raise ValueError(f"{name} must be strictly positive.")
    if unit_interval and not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1].")
    return value


def _fear_threshold(balance, coefficient, mu):
    """Threshold kernel for effective a=gamma (m1) or a=gamma+1 (m2)."""
    scaled_balance = coefficient * balance
    if not math.isfinite(scaled_balance):
        # a can now exceed one. Avoid overflowing a*B when the final ratio
        # remains representable, without changing model 1's original route.
        ratio = (balance / mu) * coefficient
        if math.isfinite(ratio):
            return 1.0 / (1.0 + ratio)
        inverse_ratio = (mu / balance) / coefficient
        return inverse_ratio / (1.0 + inverse_ratio)
    ratio = scaled_balance / mu
    if math.isfinite(ratio):
        return 1.0 / (1.0 + ratio)
    inverse_ratio = mu / scaled_balance
    return inverse_ratio / (1.0 + inverse_ratio)


def _target_balance(fear, coefficient, mu):
    """Stable unrestricted target for F>0 and a>0; may return infinity.

    Preserve the original arithmetic ordering, including the alternative routes
    for overflowing intermediate ratios. Callers handle undefined/overflowing
    targets and apply bounds only to actual withdrawals, never theoretical ones.
    """
    if fear == 1.0:
        return 0.0
    factor = (1.0 - fear) / fear
    scale = mu / coefficient
    if not math.isfinite(factor):
        ratio = mu / fear
        if coefficient > 1.0 and not math.isfinite(ratio):
            # With a>1, mu/F can overflow although (mu/a)/F is finite.
            return (scale / fear) * (1.0 - fear)
        return ratio * (1.0 - fear) / coefficient
    if not math.isfinite(scale):
        return factor * mu / coefficient
    if coefficient > 1.0 and scale < float_info.min:
        # Dividing a subnormal mu first can lose a representable final target.
        return (factor * mu) / coefficient
    return factor * scale


def _evaluate_outcome(balance, fear, coefficient, mu, theta_initial, final_threshold=None):
    """Evaluate one model from B_initial, without mutating any agent state."""
    remaining = balance
    withdrawal = 0.0
    if fear > theta_initial:
        remaining = _target_balance(fear, coefficient, mu)
        tolerance = 32 * math.ulp(balance)
        if not math.isfinite(remaining) or not (-tolerance <= remaining <= balance + tolerance):
            raise ArithmeticError("Target balance is non-finite or outside initial wealth.")
        remaining = min(balance, max(0.0, remaining))
        withdrawal = balance - remaining
    if final_threshold is not None:
        theta_final = final_threshold(remaining, coefficient, mu)
    elif fear <= theta_initial:
        theta_final = theta_initial
    else:
        theta_final = _fear_threshold(remaining, coefficient, mu)
    if not math.isfinite(theta_final) or not 0 <= theta_final <= 1:
        raise ArithmeticError("Final threshold must be finite and in [0, 1].")
    if not (
        0 <= withdrawal <= balance and 0 <= remaining <= balance
        and math.isclose(balance, withdrawal + remaining, rel_tol=1e-12, abs_tol=0)
    ):
        raise ArithmeticError("Withdrawal does not conserve initial wealth.")
    if fear > theta_initial and not math.isclose(theta_final, fear, rel_tol=1e-12, abs_tol=1e-14):
        raise ArithmeticError("Final threshold does not match fear at the target balance.")
    return remaining, withdrawal, theta_final


class Agent:
    __slots__ = (
        "initial_balance", "balance", "sensitivity", "risk_aversion",
        "category_mean_initial", "customer_type", "treatment_group", "exposure",
        "theta_initial", "theta_final", "observed_tweet_count",
        "realized_exposure", "negative_signal", "fear", "withdrawal_amount",
        "remaining_balance", "withdrawal_decided",
        "_threshold_balance", "_threshold_gamma", "_threshold_mu", "_threshold_value",
        "theta_initial_m2", "theta_final_m2", "withdrawal_amount_m2", "remaining_balance_m2",
        "observed_negative_sum", "sentiment_signals", "sentiment_fears", "scenario_outcomes",
    )

    def __init__(
        self, balance, sensitivity, risk_aversion, category_mean_initial,
        customer_type, treatment_group, exposure,
    ):
        self.initial_balance = finite_real(balance, "balance", positive=True)
        self.balance = self.initial_balance
        self.sensitivity = finite_real(sensitivity, "lambda", unit_interval=True)
        self.risk_aversion = finite_real(risk_aversion, "gamma", unit_interval=True)
        self.category_mean_initial = finite_real(
            category_mean_initial, "category_mean_initial", positive=True
        )
        if customer_type not in ("retail", "corporate"):
            raise ValueError("customer_type must be retail or corporate.")
        if treatment_group not in ("control", "treatment"):
            raise ValueError("treatment_group must be control or treatment.")
        self.customer_type = customer_type
        self.treatment_group = treatment_group
        self.exposure = finite_real(exposure, "exposure", unit_interval=True)
        self.theta_initial = (
            _fear_threshold(self.initial_balance, self.risk_aversion, self.category_mean_initial)
            if type(self) is Agent else self.calculate_fear_threshold(
                self.initial_balance, self.risk_aversion, self.category_mean_initial
            )
        )
        # Identity checks are safe for these immutable floats and detect public
        # state reassignment, including numerically equal but invalid bools.
        self._threshold_balance = self.initial_balance
        self._threshold_gamma = self.risk_aversion
        self._threshold_mu = self.category_mean_initial
        self._threshold_value = self.theta_initial
        self.theta_final = self.theta_initial
        self.theta_initial_m2 = _fear_threshold(
            self.initial_balance, self.risk_aversion + 1.0, self.category_mean_initial
        )
        self.theta_final_m2 = self.theta_initial_m2
        self.observed_tweet_count = 0
        self.realized_exposure = 0.0
        self.negative_signal = 0.0
        self.observed_negative_sum = 0.0
        self.sentiment_signals = (0.0, 0.0, 0.0)
        self.sentiment_fears = (0.0, 0.0, 0.0)
        # Indexed by (mean, log, exp), then (m1, m2). Each outcome is the
        # stable kernel's (remaining, withdrawal, final threshold) tuple.
        self.scenario_outcomes = None
        self.fear = 0.0
        self.withdrawal_amount = 0.0
        self.remaining_balance = self.initial_balance
        self.withdrawal_amount_m2 = 0.0
        self.remaining_balance_m2 = self.initial_balance
        self.withdrawal_decided = False

    @property
    def cell_id(self):
        return f"{self.customer_type}_{self.treatment_group}"

    @property
    def theta_initial_m1(self):
        return self.theta_initial

    @property
    def theta_final_m1(self):
        return self.theta_final

    @property
    def withdrawal_amount_m1(self):
        return self.withdrawal_amount

    @property
    def remaining_balance_m1(self):
        return self.remaining_balance

    @property
    def withdrew_m1(self):
        return int(self.withdrawal_amount > 0)

    @property
    def withdrew_m2(self):
        return int(self.withdrawal_amount_m2 > 0)

    @staticmethod
    def calculate_fear_threshold(balance, gamma, category_mean_initial):
        """Return 1 / (1 + gamma * balance / mu), using the fixed initial mu."""
        balance = finite_real(balance, "balance")
        if balance < 0:
            raise ValueError("balance must be non-negative.")
        gamma = finite_real(gamma, "gamma", unit_interval=True)
        mu = finite_real(category_mean_initial, "category_mean_initial", positive=True)
        return _fear_threshold(balance, gamma, mu)

    def decide_withdrawal(self, negative_signal):
        """Commit all six strict decisions only after every result passes.

        The return value and legacy balance/outcome fields represent model 1.
        The mutable legacy balance never supplies either model's initial wealth.
        """
        if self.withdrawal_decided:
            raise RuntimeError("Withdrawal decision has already been applied.")
        signal = finite_real(negative_signal, "negative_signal", unit_interval=True)
        sensitivity = finite_real(self.sensitivity, "lambda", unit_interval=True)
        balance = finite_real(self.initial_balance, "balance", positive=True)
        gamma = finite_real(self.risk_aversion, "gamma", unit_interval=True)
        mu = finite_real(self.category_mean_initial, "category_mean_initial", positive=True)
        theta1 = finite_real(self.theta_initial, "theta_initial", unit_interval=True)
        signals = sentiment_signals_from_mean(signal)
        fears = tuple(sensitivity * value for value in signals)
        shared_unchanged = (
            self.initial_balance is self._threshold_balance
            and self.risk_aversion is self._threshold_gamma
            and self.category_mean_initial is self._threshold_mu
        )
        coefficient2 = gamma + 1.0
        theta2 = (self.theta_initial_m2 if shared_unchanged
                  else _fear_threshold(balance, coefficient2, mu))
        theta2 = finite_real(theta2, "theta_initial_m2", unit_interval=True)
        outcomes = []
        for fear in fears:
            reuse_m1 = (
                type(self) is Agent and fear <= theta1 and shared_unchanged
                and self.theta_initial is self._threshold_value
            )
            outcomes.append((
                _evaluate_outcome(
                    balance, fear, gamma, mu, theta1,
                    final_threshold=None if reuse_m1 else self.calculate_fear_threshold,
                ),
                _evaluate_outcome(balance, fear, coefficient2, mu, theta2),
            ))
        remaining, withdrawal, theta_final = outcomes[0][0]
        remaining2, withdrawal2, theta_final2 = outcomes[0][1]
        self.negative_signal = signal
        self.fear = fears[0]
        self.sentiment_signals = signals
        self.sentiment_fears = fears
        self.scenario_outcomes = tuple(outcomes)
        self.withdrawal_amount = withdrawal
        self.remaining_balance = remaining
        self.balance = remaining
        self.theta_final = theta_final
        self.theta_initial_m2 = theta2
        self.theta_final_m2 = theta_final2
        self.withdrawal_amount_m2 = withdrawal2
        self.remaining_balance_m2 = remaining2
        self.withdrawal_decided = True
        return withdrawal

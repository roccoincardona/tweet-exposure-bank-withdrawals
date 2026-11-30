"""Three sentiments x two thresholds on one shared Gemini-exposed population.

S = sum(observed negative scores) / M, where M is the entire NPZ pool.
PCG64 streams derived with SeedSequence separate population and exposure RNGs.
The paired extension preserves the current model-1 RNG sequence and outcomes.
Historical RNG/model versions may use different sequences.
All scientific calculations retain float64 precision; rounding is for display.
"""

import csv
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
import time
import uuid

import numpy as np

from agent import Agent, finite_real, _target_balance
from data import (
    DEFAULT_SENTIMENT_PATH, SENTIMENT_FUNCTIONS, hash_file, load_sentiment_scores,
    sentiment_signals_from_mean, validate_scores,
)


SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = SCRIPT_DIR / "Experiment_results.csv"
MODEL_SPECIFICATION = "gemini_negative_mean_log_exp_paired_gamma_gamma_plus_one_balance_target_v2"
EXPORT_SCHEMA_VERSION = 2
MASTER_SEED = 42
PROGRESS_INTERVAL = 10_000
CELL_ORDER = (
    "retail_control", "retail_treatment", "corporate_control", "corporate_treatment"
)
SUMMARY_ATTRIBUTES = (
    "initial_balance", "sensitivity", "risk_aversion", "theta_initial",
    "exposure", "realized_exposure", "observed_tweet_count", "negative_signal",
    "fear", "withdrawal_amount", "remaining_balance",
)
_AGGREGATION_ATTRIBUTES = SUMMARY_ATTRIBUTES + (
    "theta_initial_m2", "theta_final", "theta_final_m2",
    "withdrawal_amount_m2", "remaining_balance_m2",
)
_AGGREGATION_INDEX = {name: index for index, name in enumerate(_AGGREGATION_ATTRIBUTES)}
_SCENARIO_AGGREGATION_INDICES = tuple(_AGGREGATION_INDEX[name] for name in (
    "negative_signal", "fear", "withdrawal_amount", "remaining_balance",
    "theta_final", "theta_final_m2", "withdrawal_amount_m2", "remaining_balance_m2",
))
PAIRED_OUTCOME_COLUMNS = [
    "total_withdrawal_amount_m1", "total_withdrawal_amount_m2",
    "withdrawer_count_m1", "withdrawer_count_m2",
    "withdrawer_share_m1", "withdrawer_share_m2",
    "deposit_withdrawal_share_m1", "deposit_withdrawal_share_m2",
    "delta_total_withdrawal_amount", "delta_withdrawer_share", "delta_deposit_withdrawal_share",
]
PAIRED_GROUP_COLUMNS = PAIRED_OUTCOME_COLUMNS + [
    "mean_theta_initial_m1", "mean_theta_initial_m2",
    "mean_theta_final_m1", "mean_theta_final_m2",
    "mean_withdrawal_amount_m1", "mean_withdrawal_amount_m2",
    "mean_remaining_balance_m1", "mean_remaining_balance_m2",
    "mean_delta_withdrawal_amount", "delta_withdrawer_count",
]
PAIRED_AGENT_COLUMNS = [
    "theta_initial_m1", "theta_initial_m2", "theta_final_m1", "theta_final_m2",
    "B_star_m1", "B_star_status_m1", "B_star_m2", "B_star_status_m2",
    "B_remaining_m1", "B_remaining_m2", "W_i_m1", "W_i_m2",
    "withdrew_m1", "withdrew_m2", "delta_theta_initial", "delta_W_i", "delta_withdrew",
]
SENTIMENT_AGENT_COLUMNS = [
    "observed_negative_sum",
    *[f"S_{sentiment}" for sentiment in SENTIMENT_FUNCTIONS],
    *[f"F_{sentiment}" for sentiment in SENTIMENT_FUNCTIONS],
    *[
        column
        for sentiment in SENTIMENT_FUNCTIONS
        for model in ("m1", "m2")
        for column in (
            f"B_star_{sentiment}_{model}", f"B_star_status_{sentiment}_{model}",
            f"B_remaining_{sentiment}_{model}", f"theta_final_{sentiment}_{model}",
            f"W_i_{sentiment}_{model}", f"withdrew_{sentiment}_{model}",
        )
    ],
    *[
        column for sentiment in SENTIMENT_FUNCTIONS
        for column in (f"delta_W_i_{sentiment}", f"delta_withdrew_{sentiment}")
    ],
]
RESULT_COLUMNS = [
    "session_id", "script_run_number", "experiment_id", "repetition_in_session",
    "requested_repetitions", "model_specification", "sentiment_function", "cell_id", "customer_type",
    "treatment_group", "total_agents", "group_agents", "master_seed",
    "agent_seed", "exposure_seed", "rng_bit_generator", "numpy_version",
    "dataset_name", "source_dataset_sha256", "sentiment_backend", "sentiment_model",
    "sentiment_prompt_sha256", "sentiment_text_sha256", "sentiment_cache_format_version",
    "sentiment_metadata_json", "valid_tweet_count", "category_mean_initial",
    *[f"mean_{attribute}" for attribute in SUMMARY_ATTRIBUTES],
    "total_initial_balance", "total_withdrawal_amount", "withdrawer_count",
    "withdrawer_share", "deposit_withdrawal_share", "completed_at_utc", *PAIRED_GROUP_COLUMNS,
]
AGENT_RESULT_COLUMNS = [
    "session_id", "script_run_number", "simulation_id", "agent_id",
    "customer_type", "treatment_group", "cell_id", "B_initial", "B_star",
    "B_star_status", "B_remaining", "lambda_i", "gamma_i", "mu_category_initial",
    "S_i", "F_i", "theta_initial", "theta_final", "exposure_fraction",
    "exposure_percent", "realized_exposure_fraction", "realized_exposure_percent",
    "observed_tweet_count", "pool_tweet_count", "W_i", "withdrew",
    *PAIRED_AGENT_COLUMNS,
    *SENTIMENT_AGENT_COLUMNS,
    "master_seed", "agent_seed", "exposure_seed",
]
SAMPLE_SUMMARY_COLUMNS = [
    "session_id", "script_run_number", "simulation_id", "sentiment_function", "total_agents",
    "retail_total", "retail_control", "retail_treatment", "corporate_total",
    "corporate_control", "corporate_treatment", "mu_retail_initial",
    "mu_corporate_initial", "pool_tweet_count", "master_seed", "agent_seed", "exposure_seed",
    *PAIRED_OUTCOME_COLUMNS,
]


def validate_integer(value, name, minimum=1):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def validate_agent_count(number_of_agents):
    """Require four exactly equal experimental cells."""
    count = validate_integer(number_of_agents, "number_of_agents", 4)
    if count % 4:
        raise ValueError("number_of_agents must be a multiple of 4, at least 4.")
    return count


def ask_repetitions(input_func=input):
    while True:
        try:
            return validate_integer(
                int(input_func("How many experiment repetitions? ").strip()),
                "requested_repetitions",
            )
        except ValueError:
            print("Please enter a positive integer.")


def ask_agent_count(input_func=input):
    while True:
        try:
            return validate_agent_count(
                int(input_func("How many agents per repetition? ").strip())
            )
        except ValueError:
            print("Please enter an integer of at least 4, a multiple of 4.")


def ask_confirmation(
    repetitions, number_of_agents, results_path=RESULTS_PATH, input_func=input,
):
    while True:
        answer = input_func(
            f"Run {repetitions} samples with {number_of_agents} agents each, "
            f"{number_of_agents // 4} per retail/corporate x control/treatment cell? "
            "Each sample uses the entire precomputed Gemini NPZ pool, with "
            "mean/log/exp transforms of sum(observed scores)/M and paired "
            "gamma/gamma+1 balance-target decisions. "
            f"Results: {Path(results_path).resolve()}. Existing results will be "
            "replaced after the first completed sample. [y/n] "
        ).strip().lower()
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Please answer y or n.")


def create_agents(number_of_agents, random_seed=MASTER_SEED):
    """Generate attributes in blocks and permute exactly balanced arms per category.

    Exposure quotas are assigned by expose_agents using its separate RNG stream.
    Category means include both arms and are fixed before any agent decision.
    """
    count = validate_agent_count(number_of_agents)
    seed = validate_integer(random_seed, "random_seed", 0)
    rng = np.random.Generator(np.random.PCG64(seed))
    half = count // 2
    balances = np.empty(count, dtype=np.float64)
    balances[:half] = rng.lognormal(mean=np.log(5000.0), sigma=1.5, size=half)
    balances[half:] = rng.lognormal(mean=np.log(90000.0), sigma=2.3, size=half)
    if not np.isfinite(balances).all() or np.any(balances <= 0):
        raise ValueError("Generated initial balances must be finite and strictly positive.")
    means = (
        float(balances[:half].mean(dtype=np.float64)),
        float(balances[half:].mean(dtype=np.float64)),
    )
    for mu in means:
        finite_real(mu, "category_mean_initial", positive=True)
    sensitivities = rng.beta(2, 2, size=count)
    gammas = np.empty(count, dtype=np.float64)
    gammas[:half] = rng.beta(2, 3, size=half)
    gammas[half:] = rng.beta(3, 2, size=half)
    # A permutation, not independent Bernoulli draws, guarantees exact balance.
    arms = np.repeat(np.array([0, 1], dtype=np.int8), half // 2)
    agents = []
    for category_index, customer_type in enumerate(("retail", "corporate")):
        assignments = rng.permutation(arms)
        offset = category_index * half
        for index, arm in enumerate(assignments, start=offset):
            agents.append(Agent(
                balance=balances[index], sensitivity=sensitivities[index],
                risk_aversion=gammas[index], category_mean_initial=means[category_index],
                customer_type=customer_type,
                treatment_group="treatment" if arm else "control", exposure=0.0,
            ))
    return agents


def calculate_negative_signal(observed_negative_sum, tweet_count):
    """S_i = sum(scores[j] for observed j) / M; M is never observed count k_i."""
    count = validate_integer(tweet_count, "tweet_count")
    observed_sum = finite_real(observed_negative_sum, "observed_negative_sum")
    # Only correct a few ulps of summation/subtraction error at the boundaries.
    tolerance = 32 * math.ulp(float(count))
    return _negative_signal_from_sum(observed_sum, count, tolerance)


def calculate_sentiment_signals(observed_negative_sum, tweet_count):
    """Return (S_mean, S_log, S_exp) from a single A/M normalization."""
    return sentiment_signals_from_mean(calculate_negative_signal(observed_negative_sum, tweet_count))


def _negative_signal_from_sum(observed_sum, count, tolerance):
    """Validate a newly computed sum, using the pool's prepared M/tolerance."""
    if not math.isfinite(observed_sum):
        raise ValueError("observed_negative_sum must be finite.")
    if observed_sum < -tolerance or observed_sum > count + tolerance:
        raise ValueError("observed_negative_sum must be between zero and M.")
    return min(1.0, max(0.0, observed_sum / count))


class _PreparedScorePool:
    """Run-local constants over validated scores, never a public array cache."""
    __slots__ = ("scores", "tweet_count", "total_negative", "tolerance")

    def __init__(self, scores, total_negative=None):
        self.scores = scores
        self.tweet_count = int(scores.size)
        self.total_negative = (float(scores.sum(dtype=np.float64)) if total_negative is None
                               else finite_real(total_negative, "total_negative"))
        self.tolerance = 32 * math.ulp(float(self.tweet_count))
        _negative_signal_from_sum(self.total_negative, self.tweet_count, self.tolerance)


def expose_agents(
    agents, negative_scores, random_seed, progress_interval=PROGRESS_INTERVAL,
    *, total_negative=None, draw_exposure=True,
):
    """Assign quotas and sample exact uniform subsets with O(N+M) memory.

    k=round(e*M), clipped to [0,M], uses ties-to-even rounding. Realized exposure
    k/M can differ from e by at most 1/(2*M). No within-agent replacement; overlap
    across agents is allowed. For k>M/2, sample the uniform excluded subset.
    Pass draw_exposure=False to evaluate explicitly supplied Agent exposures.
    The caller may pass the float64 total computed once for the entire session.
    """
    seed = validate_integer(random_seed, "random_seed", 0)
    validate_integer(progress_interval, "progress_interval", 0)
    scores = validate_scores(negative_scores)
    pool = _PreparedScorePool(scores, total_negative)
    _expose_agents_prepared(agents, pool, seed, progress_interval, draw_exposure=draw_exposure)


def _expose_agents_prepared(
    agents, pool, random_seed, progress_interval=PROGRESS_INTERVAL, *, draw_exposure=True,
):
    """Exact original sampling/RNG sequence over a run-owned prepared pool."""
    scores, tweet_count = pool.scores, pool.tweet_count
    total_negative, tolerance = pool.total_negative, pool.tolerance
    rng = np.random.Generator(np.random.PCG64(random_seed))
    if draw_exposure:
        # A single vectorized U(0,.25) draw plus the arm offset gives exactly
        # U(0,.25) for controls and U(.75,1) for treatment in both categories.
        quotas = rng.uniform(0.0, 0.25, size=len(agents))
        for agent, quota in zip(agents, quotas):
            agent.exposure = float(quota + (0.75 if agent.treatment_group == "treatment" else 0.0))
    observed_counts = np.fromiter(
        (max(0, min(tweet_count, round(
            finite_real(agent.exposure, "exposure", unit_interval=True) * tweet_count
        ))) for agent in agents), dtype=np.int64, count=len(agents),
    )
    for position, (agent, observed_count) in enumerate(zip(agents, observed_counts), 1):
        if observed_count == 0:
            observed_sum = 0.0
        elif observed_count == tweet_count:
            observed_sum = total_negative
        elif observed_count <= tweet_count // 2:
            indices = rng.choice(tweet_count, size=int(observed_count), replace=False, shuffle=False)
            observed_sum = float(scores[indices].sum(dtype=np.float64))
        else:
            indices = rng.choice(
                tweet_count, size=int(tweet_count - observed_count), replace=False, shuffle=False
            )
            observed_sum = float(total_negative - scores[indices].sum(dtype=np.float64))
        agent.observed_tweet_count = int(observed_count)
        agent.realized_exposure = observed_count / tweet_count
        agent.observed_negative_sum = observed_sum
        agent.negative_signal = _negative_signal_from_sum(observed_sum, tweet_count, tolerance)
        if progress_interval and (position % progress_interval == 0 or position == len(agents)):
            print(f"Exposure progress: {position:,}/{len(agents):,} agents")


def apply_withdrawals(agents):
    for agent in agents:
        agent.decide_withdrawal(agent.negative_signal)


class _PopulationAggregation:
    __slots__ = (
        "totals", "counts", "withdrawers", "withdrawers_m2", "category_counts",
        "category_means", "total", "sentiment_function", "by_sentiment",
    )

    def __init__(self, totals, counts, withdrawers, withdrawers_m2, category_counts, category_means):
        self.totals = totals
        self.counts = counts
        self.withdrawers = withdrawers
        self.withdrawers_m2 = withdrawers_m2
        self.category_counts = category_counts
        self.category_means = category_means
        self.total = sum(category_counts.values())
        self.sentiment_function = "mean"
        self.by_sentiment = None


def _aggregate_population(agents):
    """Collect all six outcomes in one population pass, preserving sum order."""
    totals = {
        sentiment: {cell: np.zeros(len(_AGGREGATION_ATTRIBUTES), dtype=np.float64) for cell in CELL_ORDER}
        for sentiment in SENTIMENT_FUNCTIONS
    }
    counts = dict.fromkeys(CELL_ORDER, 0)
    withdrawers = {sentiment: dict.fromkeys(CELL_ORDER, 0) for sentiment in SENTIMENT_FUNCTIONS}
    withdrawers_m2 = {sentiment: dict.fromkeys(CELL_ORDER, 0) for sentiment in SENTIMENT_FUNCTIONS}
    category_counts = {"retail": 0, "corporate": 0}
    category_means = {}
    for agent in agents:
        cell = agent.cell_id
        if cell not in counts:
            raise ValueError(f"Unknown cell: {cell}")
        category = agent.customer_type
        if category in category_means and (
            category_means[category] != agent.category_mean_initial
        ):
            raise ValueError("Category initial mean must be shared across both arms.")
        category_means[category] = agent.category_mean_initial
        category_counts[category] += 1
        counts[cell] += 1
        shared_values = [getattr(agent, attribute) for attribute in _AGGREGATION_ATTRIBUTES]
        for sentiment_index, sentiment in enumerate(SENTIMENT_FUNCTIONS):
            # Shared attributes are read once; only scenario fields change.
            # Undecided agents retain the public summary API's initial values.
            scenario_values = shared_values.copy()
            if agent.withdrawal_decided:
                outcome1, outcome2 = agent.scenario_outcomes[sentiment_index]
                scenario_metrics = (
                    agent.sentiment_signals[sentiment_index], agent.sentiment_fears[sentiment_index],
                    outcome1[1], outcome1[0],
                    outcome1[2], outcome2[2], outcome2[1], outcome2[0],
                )
                for index, value in zip(_SCENARIO_AGGREGATION_INDICES, scenario_metrics):
                    scenario_values[index] = value
            values = totals[sentiment][cell]
            for index, value in enumerate(scenario_values):
                values[index] += value
            withdrawers[sentiment][cell] += scenario_values[_AGGREGATION_INDEX["withdrawal_amount"]] > 0.0
            withdrawers_m2[sentiment][cell] += scenario_values[_AGGREGATION_INDEX["withdrawal_amount_m2"]] > 0.0
    by_sentiment = {}
    for sentiment in SENTIMENT_FUNCTIONS:
        current = _PopulationAggregation(
            totals[sentiment], counts, withdrawers[sentiment], withdrawers_m2[sentiment],
            category_counts, category_means,
        )
        current.sentiment_function = sentiment
        by_sentiment[sentiment] = current
    # The root remains the mean view for existing internal callers. Only it
    # owns the three-view mapping (no reference cycle retaining populations).
    mean_view = by_sentiment["mean"]
    aggregation = _PopulationAggregation(
        mean_view.totals, counts, mean_view.withdrawers, mean_view.withdrawers_m2,
        category_counts, category_means,
    )
    aggregation.by_sentiment = by_sentiment
    validate_agent_count(aggregation.total)
    if any(count != aggregation.total // 4 for count in counts.values()):
        raise ValueError("Actual export population does not have four equal cells.")
    for category, count in category_counts.items():
        if count != counts[f"{category}_control"] + counts[f"{category}_treatment"]:
            raise ValueError("Category count does not match its experimental arms.")
    return aggregation


def _paired_outcome_summary(initial_total, withdrawal1, withdrawal2, withdrawers1, withdrawers2, count):
    """Shared cell/sample outcomes; both deposit shares use the same initial total."""
    if not math.isfinite(initial_total) or initial_total <= 0:
        raise ArithmeticError("Initial deposit total must be finite and strictly positive.")
    if not math.isfinite(withdrawal1) or not math.isfinite(withdrawal2):
        raise ArithmeticError("Withdrawal totals must be finite.")
    share1, share2 = withdrawers1 / count, withdrawers2 / count
    deposit1, deposit2 = withdrawal1 / initial_total, withdrawal2 / initial_total
    return {
        "total_withdrawal_amount_m1": withdrawal1, "total_withdrawal_amount_m2": withdrawal2,
        "withdrawer_count_m1": withdrawers1, "withdrawer_count_m2": withdrawers2,
        "withdrawer_share_m1": share1, "withdrawer_share_m2": share2,
        "deposit_withdrawal_share_m1": deposit1, "deposit_withdrawal_share_m2": deposit2,
        "delta_total_withdrawal_amount": withdrawal2 - withdrawal1,
        "delta_withdrawer_share": share2 - share1,
        "delta_deposit_withdrawal_share": deposit2 - deposit1,
    }


def _summaries_from_aggregation(aggregation):
    totals, counts, withdrawers = aggregation.totals, aggregation.counts, aggregation.withdrawers
    category_means = aggregation.category_means
    summaries = []
    for cell in CELL_ORDER:
        count = counts[cell]
        if count == 0:
            raise ValueError(f"Cell has no agents: {cell}")
        values = totals[cell]
        if not np.isfinite(values).all():
            raise ArithmeticError(f"Non-finite aggregate in {cell}.")
        sums = dict(zip(_AGGREGATION_ATTRIBUTES, map(float, values)))
        means = {f"mean_{attribute}": sums[attribute] / count for attribute in SUMMARY_ATTRIBUTES}
        customer_type, treatment_group = cell.split("_")
        initial_total = sums["initial_balance"]
        withdrawal_total = sums["withdrawal_amount"]
        paired = _paired_outcome_summary(
            initial_total, withdrawal_total, sums["withdrawal_amount_m2"],
            withdrawers[cell], aggregation.withdrawers_m2[cell], count,
        )
        paired.update({
            "mean_theta_initial_m1": means["mean_theta_initial"],
            "mean_theta_initial_m2": sums["theta_initial_m2"] / count,
            "mean_theta_final_m1": sums["theta_final"] / count,
            "mean_theta_final_m2": sums["theta_final_m2"] / count,
            "mean_withdrawal_amount_m1": means["mean_withdrawal_amount"],
            "mean_withdrawal_amount_m2": sums["withdrawal_amount_m2"] / count,
            "mean_remaining_balance_m1": means["mean_remaining_balance"],
            "mean_remaining_balance_m2": sums["remaining_balance_m2"] / count,
            "mean_delta_withdrawal_amount": sums["withdrawal_amount_m2"] / count - means["mean_withdrawal_amount"],
            "delta_withdrawer_count": aggregation.withdrawers_m2[cell] - withdrawers[cell],
        })
        summaries.append({
            "sentiment_function": aggregation.sentiment_function,
            "cell_id": cell, "customer_type": customer_type,
            "treatment_group": treatment_group, "group_agents": count,
            "category_mean_initial": category_means[customer_type], **means,
            "total_initial_balance": initial_total,
            "total_withdrawal_amount": withdrawal_total,
            "withdrawer_count": withdrawers[cell],
            "withdrawer_share": withdrawers[cell] / count,
            "deposit_withdrawal_share": withdrawal_total / initial_total,
            **paired,
        })
    return summaries


def _all_summaries_from_aggregation(aggregation):
    return [
        summary for sentiment in SENTIMENT_FUNCTIONS
        for summary in _summaries_from_aggregation(aggregation.by_sentiment[sentiment])
    ]


def summarize_groups(agents):
    """Return twelve rows: mean's four cells, then log's, then exp's."""
    return _all_summaries_from_aggregation(_aggregate_population(agents))


def recover_next_script_run_number(results_path=RESULTS_PATH):
    """Best-effort recovery of the run counter from any previous CSV schema."""
    path = Path(results_path)
    if not path.exists():
        return 1
    try:
        with path.open("r", newline="", encoding="utf-8") as results_file:
            reader = csv.DictReader(results_file)
            maximum_run = 0
            if not reader.fieldnames or "script_run_number" not in reader.fieldnames:
                raise ValueError("script_run_number column is unavailable")
            for row in reader:
                maximum_run = max(maximum_run, int(row["script_run_number"]))
            if maximum_run < 1:
                raise ValueError("no valid script_run_number values were found")
            return maximum_run + 1
    except (OSError, TypeError, ValueError, KeyError) as exc:
        print("Warning: the previous script_run_number could not be recovered; "
              f"numbering restarts at 1 ({exc}).")
        return 1


def _replace_results_with_retries(temporary_path, path):
    """Retry only access failures, always using the same closed, complete CSV."""
    delays = (0.1, 0.3, 0.6)
    original_error = None
    for attempt in range(len(delays) + 1):
        try:
            os.replace(temporary_path, path)
            return
        except PermissionError as exc:
            if original_error is None:
                original_error = exc
            if attempt == len(delays):
                if exc is original_error:
                    raise
                raise original_error from exc
            time.sleep(delays[attempt])


def write_results_atomically(rows, results_path=RESULTS_PATH, fieldnames=RESULT_COLUMNS):
    """Write once, replace atomically, and return the actual destination Path.

    After bounded PermissionError retries, reserve a unique alternate CSV in the
    same directory and atomically replace that owned reservation. Never overwrite
    a pre-existing alternate file. A complete temporary is retained if neither
    destination can be committed; partial writes and unused reservations are not.
    """
    path = Path(results_path).resolve()
    temporary_path = None
    temporary_complete = False
    alternate_path = None
    alternate_saved = False
    replacement_error = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as results_file:
            temporary_path = Path(results_file.name)
            writer = csv.DictWriter(results_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            results_file.flush()
            os.fsync(results_file.fileno())
        temporary_complete = True
        try:
            _replace_results_with_retries(temporary_path, path)
            return path
        except PermissionError as exc:
            replacement_error = exc

        # mkstemp reserves the name exclusively, including in case of collisions.
        # Only our empty reservation may be replaced, never an existing CSV.
        descriptor, alternate_name = tempfile.mkstemp(
            dir=path.parent, prefix=f"{path.stem}.recovered.", suffix=".csv"
        )
        alternate_path = Path(alternate_name)
        os.close(descriptor)
        _replace_results_with_retries(temporary_path, alternate_path)
        alternate_saved = True
    except OSError as exc:
        recovery = (
            f"Complete updated CSV preserved at: {temporary_path}."
            if temporary_complete else "No complete updated CSV was produced."
        )
        diagnostic = (
            f" Replacement error: {replacement_error!r} ({replacement_error}). Alternative destination: "
            f"{alternate_path if alternate_path is not None else f'a unique CSV in {path.parent}'}."
            if replacement_error is not None else ""
        )
        raise OSError(
            f"Results were not saved to {path}; the last saved version was preserved."
            f"{diagnostic} Save error: {exc!r} ({exc}). {recovery}"
        ) from exc
    finally:
        # A successful replace consumes the source. Any complete source still
        # present is recovery data, even after an interruption during a retry.
        if temporary_path is not None and not temporary_complete and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                pass
        if alternate_path is not None and not alternate_saved and alternate_path.exists():
            try:
                alternate_path.unlink()  # Only the unused reservation we created.
            except OSError:
                pass

    print(
        f"Results destination changed: cannot replace {path} after retries "
        f"({replacement_error!r}; {replacement_error}). The previous CSV was preserved. "
        f"Saved all accumulated session results to {alternate_path}. "
        "Subsequent samples will use this destination."
    )
    return alternate_path


def build_result_rows(
    summaries, session_id, script_run_number, experiment_id, repetition_in_session,
    requested_repetitions, total_agents, agent_seed, exposure_seed, experiment_metadata,
):
    """Return twelve rows in sentiment order and then the original cell order."""
    expected = tuple((sentiment, cell) for sentiment in SENTIMENT_FUNCTIONS for cell in CELL_ORDER)
    if tuple((summary["sentiment_function"], summary["cell_id"]) for summary in summaries) != expected:
        raise ValueError("Expected all three sentiments, each with four summaries in CELL_ORDER.")
    completed_at = datetime.now(timezone.utc).isoformat()
    return [{
        "session_id": session_id, "script_run_number": script_run_number,
        "experiment_id": experiment_id, "repetition_in_session": repetition_in_session,
        "requested_repetitions": requested_repetitions, "total_agents": total_agents,
        "agent_seed": agent_seed, "exposure_seed": exposure_seed,
        "completed_at_utc": completed_at, **experiment_metadata, **summary,
    } for summary in summaries]


def _experiment_metadata(scores_path, metadata, tweet_count, source_hash, master_seed):
    scorer = metadata["scorer"]
    return {
        "model_specification": MODEL_SPECIFICATION,
        "dataset_name": Path(scores_path).name, "source_dataset_sha256": source_hash,
        "sentiment_backend": scorer.get("backend"), "sentiment_model": scorer.get("model"),
        "sentiment_prompt_sha256": scorer.get("prompt_sha256", metadata.get("prompt_sha256")),
        "sentiment_text_sha256": metadata.get("text_sha256"),
        "sentiment_cache_format_version": metadata.get("cache_format_version"),
        "sentiment_metadata_json": json.dumps(metadata, sort_keys=True, separators=(",", ":")),
        "valid_tweet_count": tweet_count, "master_seed": master_seed,
        "rng_bit_generator": "PCG64", "numpy_version": np.__version__,
    }


def print_summary(summary):
    print(
        f"{summary['sentiment_function']} / {summary['cell_id']}: n={summary['group_agents']:,}, "
        f"mu_category={summary['category_mean_initial']:.6g}, "
        f"mean_initial_balance={summary['mean_initial_balance']:.6g}, "
        f"mean_S={summary['mean_negative_signal']:.6g}, "
        f"mean_theta_initial={summary['mean_theta_initial']:.6g}, "
        f"withdrawers={summary['withdrawer_count']} ({summary['withdrawer_share']:.2%}), "
        f"deposits_withdrawn={summary['deposit_withdrawal_share']:.2%}; "
        f"m2: mean_theta_initial={summary['mean_theta_initial_m2']:.6g}, "
        f"withdrawers={summary['withdrawer_count_m2']} ({summary['withdrawer_share_m2']:.2%}), "
        f"deposits_withdrawn={summary['deposit_withdrawal_share_m2']:.2%}, "
        f"delta_total_withdrawal={summary['delta_total_withdrawal_amount']:.6g}"
    )


def exported_target_balance(agent):
    """Model-1 compatibility API for the theoretical target and status."""
    return _exported_target_balance(
        agent.fear, agent.risk_aversion, agent.category_mean_initial,
        agent.theta_initial, agent.remaining_balance,
    )


def _exported_target_balance(fear, coefficient, mu, theta_initial, remaining):
    """Unrestricted target/status for either coefficient; reuse triggered targets."""
    if fear == 0 and coefficient == 0:
        return None, "F_and_gamma_zero"
    if fear == 0:
        return None, "F_zero"
    if coefficient == 0:
        return None, "gamma_zero"
    if fear > theta_initial:
        return remaining, "defined"
    target = _target_balance(fear, coefficient, mu)
    if not math.isfinite(target):
        return None, "not_representable"
    return target, "defined"


def _iter_agent_result_values(agents, sample_context, pool_tweet_count):
    """Stream tuples in AGENT_RESULT_COLUMNS order, binding invariants once."""
    session_id = sample_context["session_id"]
    run_number = sample_context["script_run_number"]
    simulation_id = sample_context["simulation_id"]
    master_seed = sample_context["master_seed"]
    agent_seed = sample_context["agent_seed"]
    exposure_seed = sample_context["exposure_seed"]
    for agent_id, agent in enumerate(agents, 1):
        if (
            not agent.withdrawal_decided or agent.scenario_outcomes is None
            or len(agent.sentiment_signals) != len(SENTIMENT_FUNCTIONS)
            or len(agent.sentiment_fears) != len(SENTIMENT_FUNCTIONS)
            or len(agent.scenario_outcomes) != len(SENTIMENT_FUNCTIONS)
            or any(len(pair) != 2 for pair in agent.scenario_outcomes)
        ):
            raise ValueError("Only agents with all six completed decisions can be exported.")
        scenario_values = []
        targets = []
        deltas = []
        coefficients = (agent.risk_aversion, agent.risk_aversion + 1.0)
        initial_thresholds = (agent.theta_initial, agent.theta_initial_m2)
        for fear, outcomes in zip(agent.sentiment_fears, agent.scenario_outcomes):
            for coefficient, theta, (remaining, withdrawal, theta_final) in zip(
                coefficients, initial_thresholds, outcomes,
            ):
                target, status = _exported_target_balance(
                    fear, coefficient, agent.category_mean_initial, theta, remaining,
                )
                targets.append((target, status))
                scenario_values.extend((target, status, remaining, theta_final, withdrawal, int(withdrawal > 0)))
            deltas.extend((outcomes[1][1] - outcomes[0][1], int(outcomes[1][1] > 0) - int(outcomes[0][1] > 0)))
        target, status = targets[0]
        target2, status2 = targets[1]
        withdrawal1, withdrawal2 = agent.withdrawal_amount, agent.withdrawal_amount_m2
        withdrew1, withdrew2 = scenario_values[5], scenario_values[11]
        yield (
            session_id, run_number, simulation_id, agent_id,
            agent.customer_type, agent.treatment_group, agent.cell_id,
            agent.initial_balance, target, status, agent.remaining_balance,
            agent.sensitivity, agent.risk_aversion, agent.category_mean_initial,
            agent.negative_signal, agent.fear, agent.theta_initial, agent.theta_final,
            agent.exposure, 100 * agent.exposure, agent.realized_exposure,
            100 * agent.realized_exposure, agent.observed_tweet_count, pool_tweet_count,
            withdrawal1, withdrew1,
            agent.theta_initial, agent.theta_initial_m2, agent.theta_final, agent.theta_final_m2,
            target, status, target2, status2, agent.remaining_balance, agent.remaining_balance_m2,
            withdrawal1, withdrawal2, withdrew1, withdrew2,
            agent.theta_initial_m2 - agent.theta_initial, *deltas[:2],
            agent.observed_negative_sum, *agent.sentiment_signals, *agent.sentiment_fears,
            *scenario_values, *deltas,
            master_seed, agent_seed, exposure_seed,
        )


def iter_agent_result_rows(agents, sample_context, pool_tweet_count):
    """Dictionary compatibility API; production CSV serialization uses tuples."""
    # Preserve the former dictionary API's extra/missing context keys too.
    context = dict.fromkeys(AGENT_RESULT_COLUMNS[:3] + AGENT_RESULT_COLUMNS[-3:])
    context.update(sample_context)
    agent_columns = AGENT_RESULT_COLUMNS[3:-3]
    for values in _iter_agent_result_values(agents, context, pool_tweet_count):
        yield {**sample_context, **dict(zip(agent_columns, values[3:-3]))}


def build_sample_summary(agents, sample_context, pool_tweet_count):
    """Compatibility API: return the mean sample summary of the shared population."""
    return _sample_summary_from_aggregation(_aggregate_population(agents), sample_context, pool_tweet_count)


def build_sample_summaries(agents, sample_context, pool_tweet_count):
    """Return three sample summaries without regenerating or recounting agents."""
    aggregation = _aggregate_population(agents)
    return _all_sample_summaries_from_aggregation(aggregation, sample_context, pool_tweet_count)


def _all_sample_summaries_from_aggregation(aggregation, sample_context, pool_tweet_count):
    return [
        _sample_summary_from_aggregation(aggregation.by_sentiment[sentiment], sample_context, pool_tweet_count)
        for sentiment in SENTIMENT_FUNCTIONS
    ]


def _sample_summary_from_aggregation(aggregation, sample_context, pool_tweet_count):
    counts, category_counts = aggregation.counts, aggregation.category_counts
    means = aggregation.category_means
    withdrawal1_index = _AGGREGATION_ATTRIBUTES.index("withdrawal_amount")
    withdrawal2_index = _AGGREGATION_ATTRIBUTES.index("withdrawal_amount_m2")
    initial_total = sum(float(aggregation.totals[cell][0]) for cell in CELL_ORDER)
    withdrawal1 = sum(float(aggregation.totals[cell][withdrawal1_index]) for cell in CELL_ORDER)
    withdrawal2 = sum(float(aggregation.totals[cell][withdrawal2_index]) for cell in CELL_ORDER)
    paired = _paired_outcome_summary(
        initial_total, withdrawal1, withdrawal2,
        sum(aggregation.withdrawers.values()), sum(aggregation.withdrawers_m2.values()), aggregation.total,
    )
    return {
        **sample_context, "sentiment_function": aggregation.sentiment_function,
        "total_agents": aggregation.total, **counts,
        "retail_total": category_counts["retail"],
        "corporate_total": category_counts["corporate"],
        "mu_retail_initial": means["retail"], "mu_corporate_initial": means["corporate"],
        "pool_tweet_count": pool_tweet_count,
        **paired,
    }


def _write_export_manifest(path, manifest):
    """Publish the completion boundary atomically; an old boundary stays valid."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=".manifest.", suffix=".tmp", delete=False,
        ) as destination:
            temporary_path = Path(destination.name)
            json.dump(manifest, destination, sort_keys=True, indent=2, allow_nan=False)
            destination.write("\n")
            destination.flush()
            os.fsync(destination.fileno())
        _replace_results_with_retries(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                pass


class SessionExports:
    """Append-only session CSVs, with rollback and an authoritative commit manifest.

    The files are opened once per session. Each sample is flushed/fsynced before
    publishing the manifest. No simultaneous atomicity of the CSVs is claimed:
    after a crash only the row/byte prefixes in manifest.json are committed.
    """

    def __init__(self, export_root, session_id, script_run_number):
        self.directory = Path(export_root).resolve() / session_id
        self.agent_path = self.directory / "Agent_results.csv"
        self.sample_path = self.directory / "Sample_summary.csv"
        self.manifest_path = self.directory / "manifest.json"
        self.session_id = session_id
        self.script_run_number = script_run_number
        self.last_complete = 0
        self.agent_row_count = 0
        self.sample_row_count = 0
        self._files = ExitStack()

    def __enter__(self):
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        self.directory.mkdir()  # Never reuse a previous session directory.
        try:
            self.agent_file = self._files.enter_context(self.agent_path.open(
                "x+", newline="", encoding="utf-8"
            ))
            self.sample_file = self._files.enter_context(self.sample_path.open(
                "x+", newline="", encoding="utf-8"
            ))
            self.agent_writer = csv.writer(self.agent_file)
            self.sample_writer = csv.DictWriter(self.sample_file, fieldnames=SAMPLE_SUMMARY_COLUMNS)
            self.agent_writer.writerow(AGENT_RESULT_COLUMNS)
            self.sample_writer.writeheader()
            self._sync()
            self._offsets = (self.agent_file.tell(), self.sample_file.tell())
            _write_export_manifest(self.manifest_path, self._manifest(0, 0, None))
        except BaseException:
            self._files.close()
            raise
        print(f"Agent CSV: {self.agent_path}")
        print(f"Sample CSV: {self.sample_path}")
        print(f"Export completion manifest: {self.manifest_path}")
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self._files.close()
        finally:
            print(f"Last fully exported sample: {self.last_complete}. Manifest: {self.manifest_path}")

    def _sync(self):
        for destination in (self.agent_file, self.sample_file):
            destination.flush()
            os.fsync(destination.fileno())

    def _manifest(self, simulation_id, agent_rows, aggregate_path):
        return {
            "format_version": EXPORT_SCHEMA_VERSION, "session_id": self.session_id,
            "model_specification": MODEL_SPECIFICATION,
            "sentiment_functions": list(SENTIMENT_FUNCTIONS), "threshold_models": ["m1", "m2"],
            "script_run_number": self.script_run_number,
            "last_complete_simulation_id": simulation_id,
            "agent_row_count": agent_rows,
            "sample_row_count": simulation_id * len(SENTIMENT_FUNCTIONS),
            "aggregate_row_count": simulation_id * len(SENTIMENT_FUNCTIONS) * len(CELL_ORDER),
            "agent_csv": str(self.agent_path), "sample_csv": str(self.sample_path),
            "agent_csv_bytes": self.agent_file.tell(),
            "sample_csv_bytes": self.sample_file.tell(),
            "aggregate_csv": str(aggregate_path) if aggregate_path is not None else None,
        }

    def _rollback(self):
        failures = []
        for destination, offset in zip((self.agent_file, self.sample_file), self._offsets):
            try:
                destination.seek(offset)
                destination.truncate()
                destination.flush()
                os.fsync(destination.fileno())
            except Exception as exc:
                failures.append(f"{destination.name}: {exc!r}")
        return failures

    def save_sample(self, agents, sample_context, sample_summaries, save_aggregate):
        """Commit the full six-scenario sample after all CSVs are durably saved."""
        simulation_id = sample_context["simulation_id"]
        if simulation_id != self.last_complete + 1:
            raise ValueError("Samples must be exported once, in consecutive order.")
        if tuple(row["sentiment_function"] for row in sample_summaries) != SENTIMENT_FUNCTIONS:
            raise ValueError("A complete sample requires mean, log and exp summaries in order.")
        pool_tweet_count = sample_summaries[0]["pool_tweet_count"]
        for row in sample_summaries:
            if (
                any(row[key] != value for key, value in sample_context.items())
                or row["total_agents"] != len(agents)
                or row["pool_tweet_count"] != pool_tweet_count
            ):
                raise ValueError("All sample summaries must describe the same shared population.")
        aggregate_path = None
        try:
            self.agent_writer.writerows(_iter_agent_result_values(
                agents, sample_context, pool_tweet_count
            ))
            self.sample_writer.writerows(sample_summaries)
            self._sync()
            aggregate_path = save_aggregate()
            manifest = self._manifest(
                simulation_id, self.agent_row_count + len(agents), aggregate_path
            )
            _write_export_manifest(self.manifest_path, manifest)
        except BaseException as exc:
            failures = self._rollback()
            message = (
                f"Sample {simulation_id} was not fully exported. "
                f"Last fully exported sample: {self.last_complete}. "
                f"Agent CSV: {self.agent_path}; sample CSV: {self.sample_path}. "
                f"Read only committed prefixes in {self.manifest_path}. "
                f"Original error: {exc!r} ({exc})."
            )
            if aggregate_path is not None:
                message += f" Aggregate CSV {aggregate_path} was already saved and may be ahead of the manifest."
            if failures:
                message += f" Rollback incomplete: {'; '.join(failures)}."
            if isinstance(exc, Exception):
                raise OSError(message) from exc
            exc.add_note(message)
            raise
        self.last_complete = simulation_id
        self.agent_row_count += len(agents)
        self.sample_row_count += len(SENTIMENT_FUNCTIONS)
        self._offsets = (manifest["agent_csv_bytes"], manifest["sample_csv_bytes"])
        return aggregate_path


def run_experiments(
    requested_repetitions, number_of_agents, master_seed=MASTER_SEED,
    results_path=None, scores_path=DEFAULT_SENTIMENT_PATH, export_root=None,
):
    """Load/hash/sum once, run independent samples, save after each complete sample."""
    count = validate_agent_count(number_of_agents)
    repetitions = validate_integer(requested_repetitions, "requested_repetitions")
    seed = validate_integer(master_seed, "master_seed", 0)
    results_path = RESULTS_PATH if results_path is None else results_path
    scores, metadata = load_sentiment_scores(scores_path)
    source_hash = hash_file(scores_path)
    # The loader owns this array. Only this run can see it; public exposure calls
    # still validate their external arrays afresh on every invocation.
    scores.flags.writeable = False
    pool = _PreparedScorePool(scores)
    experiment_metadata = _experiment_metadata(scores_path, metadata, len(scores), source_hash, seed)
    script_run_number = recover_next_script_run_number(results_path)
    session_id = str(uuid.uuid4())
    seed_sequence = np.random.SeedSequence(seed)
    completed_rows = []
    export_root = Path(results_path).resolve().parent / "Results" if export_root is None else export_root
    with SessionExports(export_root, session_id, script_run_number) as exports:
        for repetition in range(1, repetitions + 1):
            print(f"\nSample {repetition}/{repetitions}")
            sample_sequence = seed_sequence.spawn(1)[0]
            agent_stream, exposure_stream = sample_sequence.spawn(2)
            agent_seed = int(agent_stream.generate_state(1, dtype=np.uint64)[0])
            exposure_seed = int(exposure_stream.generate_state(1, dtype=np.uint64)[0])
            agents = create_agents(count, agent_seed)
            _expose_agents_prepared(agents, pool, exposure_seed)
            apply_withdrawals(agents)
            aggregation = _aggregate_population(agents)
            summaries = _all_summaries_from_aggregation(aggregation)
            for summary in summaries:
                print_summary(summary)
            rows = build_result_rows(
                summaries, session_id, script_run_number, repetition, repetition,
                repetitions, count, agent_seed, exposure_seed, experiment_metadata,
            )
            sample_context = {
                "session_id": session_id, "script_run_number": script_run_number,
                "simulation_id": repetition, "master_seed": seed,
                "agent_seed": agent_seed, "exposure_seed": exposure_seed,
            }
            sample_summaries = _all_sample_summaries_from_aggregation(aggregation, sample_context, len(scores))
            completed_rows.extend(rows)
            results_path = exports.save_sample(
                agents, sample_context, sample_summaries,
                lambda: write_results_atomically(completed_rows, results_path, RESULT_COLUMNS),
            )
            del agents  # Never retain a previous population while creating the next one.
            print(f"Saved sample {repetition} to: {Path(results_path).resolve()}")
    print(f"\nCompleted samples: {repetitions}/{repetitions}")
    print(f"Results CSV: {Path(results_path).resolve()}")
    return repetitions


def main(input_func=input, *, scores_path=DEFAULT_SENTIMENT_PATH, results_path=None,
         master_seed=MASTER_SEED, export_root=None):
    results_path = RESULTS_PATH if results_path is None else Path(results_path)
    repetitions = ask_repetitions(input_func)
    count = ask_agent_count(input_func)
    if not ask_confirmation(repetitions, count, results_path, input_func):
        print("Experiment cancelled. No data was loaded and no results were written.")
        return
    run_experiments(repetitions, count, master_seed, results_path, scores_path, export_root)


if __name__ == "__main__":
    main()

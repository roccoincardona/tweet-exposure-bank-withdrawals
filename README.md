#Tweet Exposure and Deposit Withdrawals

[Read the paper (PDF)](./paper.pdf)

# Python and R code documentation

The Python code simulates deposit withdrawals for retail and corporate agents exposed to precomputed tweet sentiment scores. `Analysis.R` performs the statistical analysis and produces tables and figures from separately selected analysis inputs.

## 1. Source files

| File | Role |
| --- | --- |
| [Main.py](Code/Main.py) | Runs the simulation: creates agents, assigns exposure, samples sentiment scores, applies withdrawal decisions, aggregates outcomes and writes results. |
| [Agent.py](Code/Agent.py) | Defines the `Agent` class and calculates each agent's withdrawal and remaining balance under the two threshold rules and three sentiment functions. |
| [Data.py](Code/Data.py) | Loads and validates the sentiment-score archive, computes the sentiment transformations and calculates the input file's SHA-256 hash. |
| [Analysis.R](Code/Analysis.R) | Analyses treatment–control differences, compares threshold rules and sentiment functions, and exports tables and figures. |

`Main.py` is the Python entry point. `Agent.py` and `Data.py` provide the functions and classes used by the simulation. `Analysis.R` is executed separately.

## 2. Running the Python simulation

### Requirements and input

Python requires **NumPy**. The remaining Python dependencies are standard-library modules.

The input is `tweets_SIVB_gemini_sentiment.npz`, containing precomputed scores. Its location is configured by `DEFAULT_SENTIMENT_PATH` in `Data.py` and can be overridden with the `scores_path` argument of `run_experiments()`.

The archive must contain:

| NPZ entry | Required content |
| --- | --- |
| `scores` | A nonempty, one-dimensional numeric array of finite values between 0 and 1. |
| `metadata` | A scalar JSON string containing `row_count`, `score_columns` and a `scorer` object. `row_count` must match the array length, and `score_columns` must be `["negative_score"]`. |

`Data.py` loads the scores as `float64`, preserving their order, zero values and repeated entries. The simulation uses these stored scores; sentiment scoring is completed before execution.

### Execution

From the directory containing the scripts, run:

```bash
python Main.py
```

The program asks for:

1. The number of repetitions.
2. The number of agents per repetition.
3. Confirmation to start the run.

The number of repetitions must be a positive integer. The number of agents must be at least four and divisible by four, so that each experimental cell contains the same number of agents.

The simulation can also be called through `run_experiments()` in `Main.py`. Its parameters are:

| Parameter | Purpose | Default |
| --- | --- | --- |
| `requested_repetitions` | Number of independently generated populations. | Required. |
| `number_of_agents` | Agents in each population. | Required. |
| `master_seed` | Seed used to derive the random streams. | `42`. |
| `scores_path` | Location of the sentiment-score NPZ. | `DEFAULT_SENTIMENT_PATH` from `Data.py`. |
| `results_path` | Destination of the aggregate CSV. | `Experiment_results.csv` beside `Main.py`. |
| `export_root` | Parent directory for individual and sample-level exports. | `Results` beside the aggregate CSV. |

A new run replaces the aggregate CSV with the current session's results after the first completed repetition. Set `results_path` to another destination to retain an earlier aggregate file.

## 3. How the Python simulation works

### Population generation

For each repetition, `create_agents()` generates a new population with four equally sized cells: `retail_control`, `retail_treatment`, `corporate_control` and `corporate_treatment`.

| Agent attribute | Retail | Corporate |
| --- | --- | --- |
| Initial balance | `rng.lognormal(mean=np.log(5000), sigma=1.5)` | `rng.lognormal(mean=np.log(90000), sigma=2.3)` |
| Sensitivity, `lambda_i` | `Beta(2, 2)` | `Beta(2, 2)` |
| Risk coefficient, `gamma_i` | `Beta(2, 3)` | `Beta(3, 2)` |

The category mean, `mu_category_initial`, is calculated from the initial balances of all agents in the category, combining control and treatment. It remains fixed throughout that repetition. Treatment assignments are randomly permuted within each category while preserving equal cell sizes.

NumPy `SeedSequence` derives separate population and exposure seeds for every repetition. Both streams use `PCG64`; the seeds and NumPy version are recorded in the aggregate output.

### Exposure and sentiment

`Main.py` draws an exposure fraction from `Uniform(0, 0.25)` for control agents and `Uniform(0.75, 1)` for treatment agents. With `M` scores in the archive, an agent observes `round(exposure * M)` indices, sampled without replacement within that agent. Different agents may observe overlapping indices.

Let `A_i` be the sum of the observed negative scores. The normalized input is `x_i = A_i / M`, where `M` is the size of the entire score pool. `Data.py` provides three transformations of this same input:

| Function | Signal |
| --- | --- |
| `mean` | `x_i` |
| `log` | `ln(1 + x_i)` |
| `exp` | `1 - exp(-x_i)` |

For each function, `Agent.py` calculates fear as `F_i = lambda_i * signal`.

### Withdrawal decisions

`Agent.decide_withdrawal()` evaluates two rules for each sentiment function. With initial balance `B_i`, fixed category mean `mu_c` and coefficient `a_i`, the initial threshold is:

```text
M1: a_i = gamma_i
M2: a_i = gamma_i + 1

theta_i = 1 / (1 + a_i * B_i / mu_c)
```

If fear is strictly greater than the threshold (`F_i > theta_i`), the agent reduces its balance to:

```text
B_remaining = ((1 - F_i) / F_i) * (mu_c / a_i)
W_i = B_i - B_remaining
```

Otherwise, the withdrawal is zero and the initial balance is retained.

Each agent therefore has six outcomes: `mean`, `log` and `exp`, each evaluated under M1 and M2. All six use the same initial balance, individual parameters, treatment assignment and observed tweet subset. Each outcome is calculated from the initial balance; withdrawals are not applied sequentially across scenarios.

## 4. Python outputs

`Main.py` saves results after each completed repetition. Each run receives a unique `session_id`.

| Generated file | Contents |
| --- | --- |
| `Experiment_results.csv` | Aggregate results: 12 rows per repetition, covering three sentiment functions × four experimental cells. Both threshold rules are stored in each row. |
| `Results/<session_id>/Agent_results.csv` | One row per agent per repetition, including initial characteristics, exposure, signals and outcomes for all six scenarios. |
| `Results/<session_id>/Sample_summary.csv` | Three rows per repetition, one per sentiment function, summarising the whole population under both rules. |
| `Results/<session_id>/manifest.json` | Session information, the last fully exported repetition, and the committed row and byte counts of the exports. |

The paths above describe the default output locations relative to the directory containing `Main.py`. `results_path` and `export_root` can change these locations. The session directory and its files are created during execution.

### Reading the aggregate results

Rows are identified by `session_id`, `experiment_id`, `sentiment_function` and `cell_id`. The principal outcome columns are:

| Column | Meaning |
| --- | --- |
| `total_initial_balance` | Sum of initial balances in the cell. |
| `total_withdrawal_amount_m1`, `total_withdrawal_amount_m2` | Total amount withdrawn under each rule. |
| `withdrawer_count_m1`, `withdrawer_count_m2` | Number of agents with a positive withdrawal under each rule. |
| `withdrawer_share_m1`, `withdrawer_share_m2` | Withdrawer count divided by the number of agents in the cell. |
| `deposit_withdrawal_share_m1`, `deposit_withdrawal_share_m2` | Total withdrawal divided by the cell's total initial balance. |
| `delta_*` | M2 minus M1 for the corresponding outcome. |

Shares are stored as fractions between 0 and 1. In the aggregate CSV, outcome columns without a model suffix refer to M1 for the row's `sentiment_function`.

In the individual export, columns such as `W_i_log_m2` identify the sentiment function and threshold rule explicitly. The unsuffixed individual outcome fields refer to `mean`/M1; fields with only an `_m2` suffix refer to `mean`/M2.

The aggregate CSV also records the input archive's hash and scoring metadata alongside the simulation configuration and random seeds.

## 5. Running the R analysis

`Analysis.R` uses **base R** and the bundled **grid** package. It contains two analysis blocks with independently configured inputs.

| Setting in `Analysis.R` | Input structure | Analysis |
| --- | --- | --- |
| `csv_path`, at the beginning of the script | One selected sentiment function, with exactly four rows per repetition: one for each experimental cell. At least two complete repetitions are required. | Comparison of M1 and M2, treatment–control effects, and withdrawal amounts. |
| `csv`, inside the final `local({ ... })` block | All three sentiment functions, with exactly 12 rows per repetition: one for each function–cell combination. | Comparison of `mean`, `log` and `exp` under both threshold rules. |

Set these two variables to the intended analysis inputs before running the script. The first block expects the selected sentiment function to have already been isolated in its input. The final block uses its own input containing all three functions.

Both inputs use `session_id`, `experiment_id` and `cell_id` to identify repetitions and groups, together with the four model-specific share columns listed above. The first block also requires `model_specification`, the model-specific total withdrawal amounts and the model-specific withdrawer counts. The final block additionally requires `sentiment_function`, `agent_seed` and `exposure_seed`.

From an R session whose working directory contains the script, run:

```r
source("Analysis.R")
```

Relative input paths are resolved against the R working directory. If a configured input is missing, interactive execution opens a file chooser. Noninteractive execution requires both paths to be set to existing files.

### Calculations

For each repetition and threshold rule, the first block calculates treatment minus control separately for retail and corporate agents. It then calculates the corporate effect minus the retail effect and compares this difference between M2 and M1.

Stored shares are multiplied by 100 for presentation. Treatment–control contrasts and differences between those contrasts are reported in percentage points. Means and 95% Student's t confidence intervals are calculated across repetition-level contrasts.

The average amount per withdrawing depositor is calculated within each cell and repetition as total withdrawal divided by withdrawer count. Cases with no withdrawers are excluded from the average plotted for this measure. The final block reports mean exposure contrasts for each sentiment function and threshold rule.

### Generated tables and figures

| Output | Contents |
| --- | --- |
| `table_1_threshold_comparison.png` | Outcome levels, treatment–control contrasts and confidence intervals under M1 and M2. |
| `figure_1_deposits_withdrawn.png` | Deposit withdrawal effects across repetitions and comparison of the corporate–retail gap between rules. |
| `figure_2_amount_per_withdrawing_depositor.png` | Average withdrawal among withdrawing depositors, with retail amounts in thousands and corporate amounts in millions. |
| `table_a1_sentiment_comparison.png` | Exposure effects under `mean`, `log` and `exp` for both threshold rules. |

Each block creates `paper_output` beside its selected input and saves its outputs there. PNG files are exported at 600 dpi. Matching SVG files are also exported when the R installation supports Cairo. Interactive execution additionally displays previews.

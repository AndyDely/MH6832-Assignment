# MH6832: Portfolio Optimization in a Binomial Market

Value iteration, policy iteration and first-visit Monte Carlo control for a finite wealth-grid investment problem.

The project uses a fixed menu of dollar allocations across 20 independent stocks. Each method produces a policy over all 60 nonterminal wealth states.

## Requirements

Tested with Python 3.10.20. The dependency versions in requirements.txt match the environment used for the reported results.

Clone the repository, or download its ZIP archive and open the extracted directory:

~~~powershell
git clone https://github.com/AndyDely/MH6832-Assignment.git
cd MH6832-Assignment
~~~

~~~powershell
python -m pip install -r requirements.txt
~~~

NumPy, pandas and Matplotlib are the only dependencies of the three experiment entry points.

## Entry points

Run these commands from the directory containing the Python files:

~~~powershell
python main_value_iteration.py --show
python main_policy_iteration.py --compare-vi --show
python main_monte_carlo.py --show
~~~

- main_value_iteration.py runs value iteration.
- main_policy_iteration.py runs policy iteration, displays Figure 2 with --show, and prints Table 1 for wealth 20, 50 and 79: the initial, first-improved and final allocations. The optional --compare-vi flag also runs VI on the same model and compares values and actions.
- main_monte_carlo.py runs all three MC experiments, checkpoint evaluations and the two final exit tests.

The MC entry point uses the full training budget by default and simulates every episode until exit. Some episodes are long.

The three commands reproduce Figure 1; Figure 2 and Table 1; and Figure 3 and Table 2, respectively. Close a displayed figure window to return to the terminal. The console reports the final initial-state values and convergence information; MC also prints the first and last checkpoint actions and the fresh-episode exit statistics.

Use --no-plot to skip creating figures. The MC entry point also accepts --quiet to suppress checkpoint progress. --show and --no-plot cannot be combined.

## In-memory results

Add -i to keep the result object after a command completes:

~~~powershell
python -i main_value_iteration.py
python -i main_policy_iteration.py
python -i main_monte_carlo.py
~~~

The result is available as run. The programs create DataFrames and figures in memory without automatically saving files.

For VI and PI:

| Attribute | Contents |
|---|---|
| run.history_df | Value at the initial wealth by sweep or policy round |
| run.policy_df | Values and actions at every wealth state |
| run.actions_df | Allocation menu, expected profit and profit variance |
| run.stocks_df | Stock return parameters |
| run.result | Values, policy, convergence status and Bellman residual |
| run.figure | Convergence figure |
| run.comparison_df | VI/PI comparison when --compare-vi is enabled |

For MC:

| Attribute | Contents |
|---|---|
| run.checkpoints_df | Policy values, optimality gaps and greedy actions at checkpoints |
| run.policy_df | Final greedy actions and actual policy values at every wealth state |
| run.action_values_df | Q estimates, first-visit counts and actual action probabilities |
| run.training_episodes_df | Training episode lengths and exit directions |
| run.exit_summary_df | Exit fractions and mean exit times for the two tested policies |
| run.exit_episodes_df | Individual fresh-test outcomes |
| run.results | Three MC result objects, including Q, counts and policy snapshots |
| run.benchmark | Converged policy-iteration benchmark |
| run.figure | Three optimality-gap curves |

Ordinary Python processes release their memory on exit. Use interactive execution or retain the returned objects in a Python session to inspect the DataFrames.

## Environment

| Setting | Value |
|---|---|
| Stocks | 20 |
| Wealth grid | 20, 21, ..., 79 |
| Initial wealth | 50 |
| Lower and upper exits | Y < 20 and Y >= 80 |
| Total-investment budgets | 10, 20, 35, 50 |
| Stock-allocation styles | Low-volatility tilt, equal weight, high-volatility tilt |
| Utility | 1 - exp(-0.02 Y), evaluated before projection |
| Weekly discount factor | 0.7 |

For stock i = 1, ..., 20:

- Up probability: 0.50 + 0.005 i.
- Up return: 0.04 + 0.005 (i - 1).
- Down return: the negative of the up return.
- Returns are independent across stocks and weeks.

The stock-only weights are (21-i)/210, 1/20 and i/210 for the three styles. Multiplying each style by each fixed budget gives 12 dollar-allocation vectors. At wealth s, only actions with total investment at most s are feasible. The remaining cash earns zero interest.

Nonterminal wealth is projected downward to the grid; discarded remainders are not carried forward. The exit trade earns a reward and terminal continuation values are zero. Rational payoff units preserve exact exit boundaries and projection.

## Algorithm settings

### Dynamic programming

- VI starts from zero and updates all states synchronously.
- Stopping rule: the maximum change between successive value vectors is at most 1e-8.
- PI initially invests 10 with equal stock allocations in every state.
- Policy evaluation solves the Bellman linear system.
- PI retains the current action when it is within 1e-12 of the best action value.
- Known-law expectations are computed by convolving independent two-point stock payoffs.

### Monte Carlo control

| Setting | Value |
|---|---|
| Runs | Exploring starts; fixed epsilon 0.1; fixed epsilon 0.3 |
| Initial Q and visit counts | Zero, independently for each run |
| Initial greedy policy | Budget 10 with equal stock allocations |
| Training episodes per run | 10,000 |
| Checkpoints | 100, 1,000, 5,000, 10,000 |
| Training seeds | 42, 43, 44 |
| Fresh exit tests per tested policy | 2,000 |
| Test seeds | 45, 46 |

Exploring starts samples a uniform nonterminal state and then a uniform feasible first action. It follows the current deterministic policy afterward. Each epsilon-greedy episode starts at wealth 50 and retains exploration from its first action.

Each complete episode supplies first-visit discounted returns for sample-mean Q updates. Greedy improvement follows the episode at visited states; unvisited states retain their actions. Fixed ties prefer the initial equal-weight action, followed by ascending action ID.

Training samples individual stock returns. At checkpoints, frozen policies are evaluated with the known model: deterministic greedy evaluation for exploring starts and actual stochastic-policy evaluation for both epsilon-greedy runs. The exit tests compare the final ES policy and the first epsilon-greedy policy, retaining its exploration.

## Full-state comparisons

analysis_tables.py combines existing result objects into action, value, value-gap and probability tables for every wealth state. It does not retrain any method.

~~~python
from environment import build_model
from experiments import run_value_iteration, run_policy_iteration
from monte_carlo_experiments import run_monte_carlo
from analysis_tables import build_all_state_tables

model = build_model()
vi = run_value_iteration(model=model)
pi = run_policy_iteration(model=model)
mc = run_monte_carlo(model=model)
tables = build_all_state_tables(vi, pi, mc)

tables.actions_df
tables.values_df
tables.gaps_df
tables.probabilities_df
tables.summary_df
~~~

MC action columns show learned greedy actions. For epsilon-greedy runs, the full policy also includes exploration probabilities. Finite training does not establish optimality at every state.

## Small debugging checks

~~~powershell
python -B smoke_check.py
python -B smoke_monte_carlo.py
~~~

These checks solve a three-stock, two-state fixture and use only a few MC episodes. They cover exact transitions, exit rewards, DP agreement, first-visit updates, exploration, policy evaluation and reproducible seeds.

smoke_notebook.py is an optional local notebook-integration check. It requires the local run.ipynb and IPython. The notebook is intentionally excluded from the repository and is not needed by any experiment entry point.

## Source files

| File | Purpose |
|---|---|
| config.py | Baseline settings |
| market.py | Stock distributions and allocation menu |
| distributions.py | Exact portfolio-payoff distributions |
| environment.py | Finite MDP and expected rewards |
| value_iteration.py | Synchronous VI |
| policy_iteration.py | Linear evaluation and policy improvement |
| reporting.py, experiments.py | DP results, plots and workflows |
| simulation.py | Stock sampling and complete episodes |
| monte_carlo.py | First-visit control and stochastic-policy evaluation |
| monte_carlo_reporting.py, monte_carlo_experiments.py | MC results, plots and workflows |
| analysis_tables.py | Full-state policy comparisons |
| main_*.py | The three standalone entry points |
| smoke_*.py | Small debugging utilities |

## Baseline results

The reported run gives V*(50) approximately 2.1345432079 from PI. VI agrees within its numerical error bound; both select budget 50 with the high-volatility tilt at wealth 50.

| MC policy | Final value at 50 | Gap from the PI benchmark |
|---|---:|---:|
| Exploring starts | 2.129324 | 0.005219 |
| Epsilon 0.1 | 2.131351 | 0.003192 |
| Epsilon 0.3 | 2.124959 | 0.009584 |

The assignment report is submitted separately. Local notebooks, cache files and generated report assets are excluded from the source upload.

"""Check local notebook integration and caching with a small model; skip the full baseline."""

import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np

from monte_carlo import MonteCarloConfig
from smoke_check import tiny_model


def main() -> None:
    notebook_path = Path(__file__).with_name("run.ipynb")
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for i, source in enumerate(sources):
        ast.parse(source, filename=f"run.ipynb:cell-{i}")
    namespace = {"__name__": "__notebook_smoke__"}
    # The first cell imports modules and defines settings without building the baseline.
    exec(compile(sources[0], "run.ipynb:setup", "exec"), namespace)
    model = tiny_model()
    namespace.update(model=model, config=model.config,
                     mc_config=MonteCarloConfig(training_episodes=3, checkpoints=(1, 2, 3), test_episodes=2))

    def forbid_large_build(*args, **kwargs):
        raise AssertionError("The notebook attempted to build a new baseline model.")

    namespace["build_model"] = forbid_large_build
    # Export is disabled by default; fail if the notebook attempts to save a figure.
    with redirect_stdout(StringIO()), patch.object(Figure, "savefig", side_effect=AssertionError("No export allowed")):
        for i, source in enumerate(sources[1:], start=1):
            exec(compile(source, f"run.ipynb:cell-{i}", "exec"), namespace)

    action_table = namespace["policy_comparison"]
    value_table = namespace["value_comparison"]
    gap_table = namespace["gap_comparison"]
    probability_table = namespace["policy_probabilities_all_states"]
    assert list(action_table["wealth"]) == [2, 3]
    assert list(action_table.columns) == ["wealth", "VI", "PI", "MC_ES", "MC_eps0.1", "MC_eps0.3"]
    assert len(namespace["table1"]) == 2
    assert len(namespace["table2"]) == 2
    assert len(namespace["figure3_caption_df"]) == 3
    assert len(namespace["monte_carlo"].training_episodes_df) == 9
    assert len(namespace["monte_carlo"].exit_episodes_df) == 4
    assert not namespace["EXPORT_FIGURES"]
    for method in action_table.columns[1:]:
        np.testing.assert_allclose(gap_table[method], value_table["PI"] - value_table[method],
                                   rtol=0, atol=1e-13)
    np.testing.assert_allclose(probability_table.groupby(["method", "wealth"])["probability"].sum(), 1)
    eps_rows = probability_table.loc[probability_table["method"].eq("MC_eps0.1")]
    assert (eps_rows.loc[~eps_rows["is_greedy"], "probability"] > 0).all()
    assert namespace["vi_pi_comparison"].attrs["values_agree"]

    # Cached outputs must prevent all three computation cells from invoking their runners again.
    original_objects = {name: namespace[name] for name in ("value_iteration", "policy_iteration", "monte_carlo")}
    namespace.update(run_value_iteration=forbid_large_build, run_policy_iteration=forbid_large_build,
                     run_monte_carlo=forbid_large_build)
    cache_cells = [source for source in sources if any(
        f'if "{name}" not in globals():' in source for name in original_objects)]
    assert len(cache_cells) == 3
    with redirect_stdout(StringIO()):
        for source in cache_cells:
            exec(source, namespace)
    assert all(namespace[name] is original_objects[name] for name in original_objects)
    print(f"Parsed {len(sources)} notebook code cells; all ran with the 3-stock, 2-state model.")
    print("Five-method action/value/gap/probability tables and report tables checked.")
    print("Cached results reused without retraining; figure export stayed disabled.")
    print("PASS: MC used 3 episodes per run and 2 fresh test episodes per tested policy only.")


if __name__ == "__main__":
    main()


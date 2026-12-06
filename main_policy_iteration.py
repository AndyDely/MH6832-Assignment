"""Policy-iteration entry point; --compare-vi compares both DP methods on the same model."""

import argparse

from config import ExperimentConfig
from experiments import print_summary, run_policy_iteration


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Run policy iteration for the agreed binomial market.")
    parser.add_argument("--max-rounds", type=int, default=1_000)
    parser.add_argument("--compare-vi", action="store_true", help="Also run VI on this model and compare values/choices.")
    parser.add_argument("--no-plot", action="store_true", help="Skip creating the in-memory figure.")
    parser.add_argument("--show", action="store_true", help="Display the figure; never save it.")
    args = parser.parse_args(argv)
    if args.show and args.no_plot:
        parser.error("--show and --no-plot cannot be used together.")
    run = run_policy_iteration(ExperimentConfig(), make_plot=not args.no_plot,
                               max_rounds=args.max_rounds, compare_vi=args.compare_vi)
    print_summary(run)
    selected_wealths = sorted({run.model.config.lower, run.model.config.initial_wealth,
                              int(run.model.config.wealth_grid[-1])})
    columns = ["wealth", "initial_action", "first_improved_action", "final_action"]
    table1 = run.policy_df.loc[run.policy_df["wealth"].isin(selected_wealths), columns]
    print("\nTable 1. Portfolio choices at representative wealth levels:")
    print(table1.to_string(index=False))
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()
    return run


if __name__ == "__main__":
    run = main()


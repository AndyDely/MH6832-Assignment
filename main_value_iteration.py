"""Value-iteration entry point; python -i main_value_iteration.py retains the result as run."""

import argparse
from dataclasses import replace

from config import ExperimentConfig
from experiments import print_summary, run_value_iteration


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Run value iteration for the agreed binomial market.")
    parser.add_argument("--eta", type=float, default=1e-8, help="Stopping tolerance (default: 1e-8).")
    parser.add_argument("--max-sweeps", type=int, default=10_000)
    parser.add_argument("--no-plot", action="store_true", help="Skip creating the in-memory figure.")
    parser.add_argument("--show", action="store_true", help="Display the figure; never save it.")
    args = parser.parse_args(argv)
    if args.show and args.no_plot:
        parser.error("--show and --no-plot cannot be used together.")
    config = replace(ExperimentConfig(), value_tolerance=args.eta)
    run = run_value_iteration(config, make_plot=not args.no_plot, max_sweeps=args.max_sweeps)
    print_summary(run)
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()
    return run


if __name__ == "__main__":
    run = main()


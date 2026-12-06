"""MC entry point: three runs, four checkpoints, two fresh exit tests and an in-memory figure."""

import argparse

from environment import FiniteMarketMDP
from monte_carlo import MonteCarloConfig
from monte_carlo_experiments import print_mc_summary, run_monte_carlo


def main(argv: list[str] | None = None, *, model: FiniteMarketMDP | None = None):
    parser = argparse.ArgumentParser(description="Run all three first-visit Monte Carlo control experiments.")
    parser.add_argument("--episodes", type=int, default=10_000, help="Training episodes per run (default: 10000).")
    parser.add_argument("--checkpoints", type=int, nargs="+", help="Increasing checkpoints ending at --episodes.")
    parser.add_argument("--test-episodes", type=int, default=2_000, help="Fresh episodes per final tested policy.")
    parser.add_argument("--no-plot", action="store_true", help="Skip creating the in-memory gap figure.")
    parser.add_argument("--show", action="store_true", help="Display the figure; never save it.")
    parser.add_argument("--quiet", action="store_true", help="Hide checkpoint progress; print final results only.")
    args = parser.parse_args(argv)
    if args.show and args.no_plot:
        parser.error("--show and --no-plot cannot be used together.")
    checkpoints = tuple(args.checkpoints) if args.checkpoints is not None else tuple(
        n for n in (100, 1_000, 5_000) if n < args.episodes) + (args.episodes,)
    try:
        mc_config = MonteCarloConfig(training_episodes=args.episodes, checkpoints=checkpoints,
                                     test_episodes=args.test_episodes)
    except ValueError as error:
        parser.error(str(error))
    run = run_monte_carlo(mc_config=mc_config, model=model, make_plot=not args.no_plot, progress=not args.quiet)
    print_mc_summary(run)
    if args.show:
        import matplotlib.pyplot as plt
        plt.show()
    return run


if __name__ == "__main__":
    run = main()


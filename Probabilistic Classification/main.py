"""Entry point for running the MLE classification benchmark suite."""

import json

from prob_mle.benchmarks import run_full_benchmark_suite


def main():
    results = run_full_benchmark_suite(output_dir="outputs")
    print(json.dumps(results["parity_summary"], indent=2))


if __name__ == "__main__":
    main()

"""benchmarks/run_all.py — Run the full DAEG PURE benchmark suite and save results/."""
from pathlib import Path

from benchmarks import noise_benchmark, continual_benchmark, scale_benchmark


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True, parents=True)

    print("=== Noise benchmark ===")
    noise_benchmark.run(out_dir)

    print("\n=== Continual learning benchmark ===")
    continual_benchmark.run(out_dir)

    print("\n=== Scale benchmark ===")
    import json
    scale_results = scale_benchmark.run()
    with open(out_dir / "scale_benchmark.json", "w") as f:
        json.dump(scale_results, f, indent=2)


if __name__ == "__main__":
    main()

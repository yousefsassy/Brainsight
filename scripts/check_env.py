"""Report the compute environment (Python, PyTorch, CUDA, GPU) for reproducibility records.

Usage:  uv run python scripts/check_env.py [--json PATH]
"""

import argparse
import json
import sys

from brainsight.reproducibility import environment_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="also write the report to this JSON file")
    args = parser.parse_args()
    info = environment_report()
    text = json.dumps(info, indent=2)
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    if not info["cuda_available"]:
        print("WARNING: no CUDA GPU visible; training will be very slow on CPU.", file=sys.stderr)


if __name__ == "__main__":
    main()

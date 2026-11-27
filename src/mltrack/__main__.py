"""python -m mltrack [--store sqlite:///mlflow.db]   then: mlflow ui --backend-store-uri sqlite:///mlflow.db"""
import argparse
import json
import logging
import warnings

from mltrack.scenario import run

warnings.filterwarnings("ignore")
logging.getLogger("mlflow").setLevel(logging.ERROR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="sqlite:///mlflow.db")
    args = ap.parse_args()
    for step, result in run(args.store).items():
        print(f"\n== {step}\n{json.dumps(result, indent=2, default=str)}")


if __name__ == "__main__":
    main()

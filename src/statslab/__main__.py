"""Run lessons: PYTHONPATH=src python -m statslab <lesson> [...] | all"""
import importlib
import json
import sys

from . import config

LESSONS = {
    "distributions": "l1_distributions",
    "interpreting": "l2_interpreting",
    "building": "l3_building",
    "mle": "l4_mle",
    "mle_uncertainty": "l5_mle_uncertainty",
    "earthquakes": "l6_earthquakes",
    "ratio": "l7_ratio",
    "bayes": "l8_bayes",
}


def main(argv):
    names = list(LESSONS) if argv in ([], ["all"]) else argv
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    for name in names:
        result = importlib.import_module(f".lessons.{LESSONS[name]}", __package__).run()
        text = json.dumps(result, indent=2, default=float)
        (config.RESULTS / f"{name}.json").write_text(text)
        print(f"== {name}\n{text}")


if __name__ == "__main__":
    main(sys.argv[1:])

"""Command line: python -m datapilot run|watch|predict|sample"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .automl import ModelResult
from .drift import drift_report
from .loading import load_data
from .pipeline import process_inbox, run_file
from .sample import make_sample


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="datapilot", description="Automated data analysis.")
    commands = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (("run", "analyse one file"), ("watch", "analyse every file dropped in a folder")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("path", type=Path, help="data file" if name == "run" else "inbox folder")
        sub.add_argument("--out", type=Path, default=Path("outputs"))
        sub.add_argument("--target", default="auto", help="column to predict, 'auto' or 'none'")
        sub.add_argument("--recipe", type=Path, help="recipe.json from an earlier run")
        if name == "watch":
            sub.add_argument("--interval", type=float, default=10, help="seconds between checks")
            sub.add_argument("--once", action="store_true", help="process waiting files, then exit")

    predict = commands.add_parser("predict", help="score new rows with a saved model")
    predict.add_argument("model", type=Path, help="model.joblib that you created")
    predict.add_argument("data", type=Path)
    predict.add_argument("--out", type=Path, default=Path("predictions.csv"))

    sample = commands.add_parser("sample", help="write the demo dataset")
    sample.add_argument("--out", type=Path, default=Path("sample_data/customers.csv"))

    args = parser.parse_args(argv)

    if args.command == "sample":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        make_sample().to_csv(args.out, index=False)
        print(f"Wrote {args.out}")
        return 0

    if args.command == "predict":
        model, data = ModelResult.load(args.model), load_data(args.data)
        model.predict(data).to_csv(args.out, index=False, encoding="utf-8-sig")
        drifted = [r for r in drift_report(model, data) if r["status"] != "stable"]
        print(f"Wrote {len(data)} predictions to {args.out}")
        for row in drifted:
            print(f"Warning: {row['status']} drift in '{row['column']}' (PSI {row['psi']})")
        return 0

    target = None if args.target.lower() == "none" else args.target
    recipe = json.loads(args.recipe.read_text("utf-8")) if args.recipe else None

    if args.command == "run":
        folder = run_file(args.path, args.out, target, recipe)
        print(f"Done. Open {folder / 'report.html'}")
        return 0

    args.path.mkdir(parents=True, exist_ok=True)
    print(f"Watching {args.path.resolve()} (Ctrl+C to stop)")
    try:
        while True:
            for name, outcome in process_inbox(args.path, args.out, target, recipe):
                print(f"{name} -> {outcome}", flush=True)
            if args.once:
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())

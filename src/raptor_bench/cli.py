"""CLI entry point. No command makes paid calls unless allowances are positive."""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    """Prepare manifests, preflight a provider, run evaluation, or generate reports."""
    load_dotenv(override=False)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    from .config import load_config
    from .data import prepare
    from .demo import run_demo
    from .indexing import Tokenizer
    from .io import write_json
    from .providers import Budget, BudgetExceeded, Gateway, ProviderFailure
    from .runner import execute, report

    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare", help="Create a frozen manifest from an official JSONL file")
    prep.add_argument("--dataset", choices=["quality", "musique"], required=True)
    prep.add_argument("--input", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--split", required=True)
    prep.add_argument("--role", choices=["pilot", "calibration", "final"], required=True)
    prep.add_argument("--size", type=int, required=True)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--per-group", type=int, default=5)
    prep.add_argument("--exclude", type=Path, action="append", default=[])
    run = subs.add_parser("run", help="Run/resume ONE manifest under explicit API allowances")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    preflight = subs.add_parser(
        "preflight", help="Catalog check; optionally one synthetic API call"
    )
    preflight.add_argument("--config", type=Path, required=True)
    preflight.add_argument("--out", type=Path, required=True)
    preflight.add_argument(
        "--call", action="store_true", help="Uses configured call/token allowance"
    )
    reporting = subs.add_parser("report", help="Report even incomplete runs with full denominator")
    reporting.add_argument("--run", type=Path, required=True)
    demo = subs.add_parser("demo", help="No-network synthetic integration demo")
    demo.add_argument("--out", type=Path, default=Path("runs/synthetic-demo"))
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            manifest = prepare(
                args.input,
                args.output,
                args.dataset,
                args.split,
                args.role,
                args.size,
                args.seed,
                args.per_group,
                args.exclude,
            )
            value = {"manifest": str(args.output), "examples": len(manifest["examples"])}
        elif args.command == "run":
            value = execute(load_config(args.config), args.manifest, args.out)
        elif args.command == "report":
            value = report(args.run)
        elif args.command == "demo":
            value = run_demo(args.out)
        else:
            config = load_config(args.config)
            gateway = Gateway(
                config.reader,
                args.out / "cache",
                Budget(args.out / "budget.json", config.limits),
                Tokenizer(),
                args.out / "api_events.jsonl",
            )
            try:
                catalog = gateway.catalog() if config.reader.models_url else None
                response = (
                    gateway.complete(
                        [{"role": "user", "content": "Reply with exactly OK."}], "preflight"
                    )
                    if args.call
                    else None
                )
                value = {
                    "catalog": catalog,
                    "synthetic_response": response,
                    "note": "Catalog presence does not prove inference entitlement",
                }
                write_json(args.out / "preflight.json", value)
            finally:
                gateway.close()
    except (ValueError, BudgetExceeded, ProviderFailure) as error:
        # These exception messages are deliberately credential-free.
        parser.exit(2, f"{type(error).__name__}: {error}\n")
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

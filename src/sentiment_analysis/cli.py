"""Command line entry point, used locally and by the Databricks job tasks."""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from sentiment_analysis.data import download
from sentiment_analysis.deploy import EndpointConfig, deploy, query, score_locally
from sentiment_analysis.evaluation import Thresholds
from sentiment_analysis.pipeline import TrainConfig, gate, train


def _bool(value: str) -> bool:
    # Job parameters arrive as strings, so flags take an explicit true/false.
    if value.lower() not in {"true", "false"}:
        raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")
    return value.lower() == "true"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sentiment", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--model-name", default="sentiment_analysis")
    version = argparse.ArgumentParser(add_help=False)
    version.add_argument("--version", help="model version (default: the challenger)")

    commands.add_parser("download", parents=[data], help="fetch the dataset")

    p = commands.add_parser("train", parents=[data, model], help="train and register a challenger")
    p.add_argument("--experiment", default="sentiment-analysis")
    p.add_argument("--train-rows", type=int, default=TrainConfig.train_rows)
    p.add_argument("--C", type=float, default=TrainConfig.C)

    p = commands.add_parser("gate", parents=[data, model, version], help="check model quality")
    p.add_argument("--min-macro-f1", type=float, default=Thresholds.min_macro_f1)

    p = commands.add_parser("deploy", parents=[model, version], help="serve a gated version")
    p.add_argument("--endpoint", required=True)
    p.add_argument("--workload-size", default="Small", choices=["Small", "Medium", "Large"])
    p.add_argument("--scale-to-zero", type=_bool, default=True, metavar="true|false")
    p.add_argument("--log-payloads", type=_bool, default=False, metavar="true|false")

    p = commands.add_parser("predict", parents=[model, version], help="score text")
    p.add_argument("text", nargs="+")
    p.add_argument("--endpoint", help="query this endpoint instead of scoring locally")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("sentiment_analysis").setLevel(logging.INFO)

    match args.command:
        case "download":
            download(args.data_dir)
        case "train":
            config = TrainConfig(train_rows=args.train_rows, C=args.C)
            train(args.data_dir, args.model_name, args.experiment, config)
        case "gate":
            thresholds = Thresholds(min_macro_f1=args.min_macro_f1)
            gate(args.data_dir, args.model_name, thresholds, args.version)
        case "deploy":
            from databricks.sdk import WorkspaceClient

            endpoint = EndpointConfig(
                args.endpoint, args.workload_size, args.scale_to_zero, args.log_payloads
            )
            deploy(WorkspaceClient(), args.model_name, endpoint, args.version)
        case "predict":
            if args.endpoint:
                from databricks.sdk import WorkspaceClient

                results = query(WorkspaceClient(), args.endpoint, args.text)
            else:
                results = score_locally(args.model_name, args.version, args.text)
            print(json.dumps(results, indent=2))

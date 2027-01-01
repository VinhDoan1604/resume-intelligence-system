"""Command line entry point: extract, index, ask, eval."""
import argparse
import sys

from src import ask, evaluate, extract, index
from src.common import UserError


def build_parser():
    parser = argparse.ArgumentParser(prog="run.py", description="Resume Intelligence System")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("extract", help="write one JSON file per resume")
    p.add_argument("--input", required=True, help="folder with PDF, JPG or PNG resumes")
    p.add_argument("--output", required=True, help="folder for the JSON files")

    p = commands.add_parser("index", help="index the extracted and raw documents")
    p.add_argument("--input", required=True, help="folder with resumes or extracted JSON")

    p = commands.add_parser("ask", help="answer questions from a JSONL file")
    p.add_argument("--questions", required=True)
    p.add_argument("--output", required=True)

    p = commands.add_parser("eval", help="compute all metrics from the labels")
    p.add_argument("--labels", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--live", action="store_true",
                   help="call the API for everything instead of reusing the responses saved in eval_cache/")
    p.add_argument("--experiments", action="store_true",
                   help="call the API for experiments whose responses are not saved (saved ones are always reported)")
    return parser


def main():
    # Windows consoles may not use UTF-8; a Vietnamese file name must not crash us.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args()
    try:
        if args.command == "extract":
            return extract.run(args.input, args.output)
        if args.command == "index":
            return index.run(args.input)
        if args.command == "ask":
            return ask.run(args.questions, args.output)
        return evaluate.run(args.labels, args.output, args.live, args.experiments)
    except UserError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

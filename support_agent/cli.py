import argparse
from dataclasses import asdict
import json
from pathlib import Path

from support_agent.agent import SupportAgent
from support_agent.config import Settings
from support_agent.evaluation import read_jsonl, summarize
from support_agent.knowledge import load_documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Grounded product-support question answering")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="Embed support documents and add them to the local index")
    ask_parser = commands.add_parser("ask", help="Ask a support question")
    ask_parser.add_argument("question")
    eval_parser = commands.add_parser("evaluate", help="Run the JSONL evaluation set")
    eval_parser.add_argument("--dataset", type=Path, default=Path("eval/questions.jsonl"))
    eval_parser.add_argument("--output", type=Path, default=Path(".support-agent/evaluation.jsonl"))
    args = parser.parse_args()
    settings = Settings.from_env()
    agent = SupportAgent(settings)
    if args.command == "ingest":
        count = agent.ingest(load_documents(settings.data_dir))
        print(f"Indexed {count} document chunks.")
    elif args.command == "ask":
        print(json.dumps(asdict(agent.ask(args.question)), ensure_ascii=False, indent=2))
    else:
        results = []
        for example in read_jsonl(args.dataset):
            response = agent.ask(example["question"])
            results.append(
                {
                    "id": example.get("id"),
                    "question": example["question"],
                    "answer": response.answer,
                    "citations": [citation.source for citation in response.citations],
                    "expected_sources": example.get("expected_sources", []),
                    "escalated": response.escalated,
                    "latency_ms": response.latency_ms,
                    "estimated_cost_usd": response.estimated_cost_usd,
                    "correct": example.get("correct"),
                    "hallucinated": example.get("hallucinated"),
                }
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as output_file:
            for result in results:
                output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(json.dumps(summarize(results), indent=2))
        print(f"Evaluation details written to {args.output}")

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def cmd_add(args: argparse.Namespace) -> None:
    from agentarts.sdk.memory import MemoryClient
    from agentarts_add import AgentArtsAdd

    space_id = os.environ["AGENTARTS_MEMORY_SPACE_ID"]
    client = MemoryClient(
        region_name=os.getenv("AGENTARTS_MEMORY_REGION"),
        api_key=os.getenv("AGENTARTS_MEMORY_API_KEY"),
    )

    with open(args.data_path, "r") as f:
        data = json.load(f)

    adder = AgentArtsAdd(space_id=space_id, client=client)
    adder.process_all_conversations(
        data=data,
        max_samples=args.max_samples,
        workers=args.add_workers,
    )


def cmd_search(args: argparse.Namespace) -> None:
    from openai import OpenAI
    from agentarts.sdk.memory import MemoryClient
    from agentarts_search import AgentArtsSearch

    space_id = os.environ["AGENTARTS_MEMORY_SPACE_ID"]
    client = MemoryClient(
        region_name=os.getenv("AGENTARTS_MEMORY_REGION"),
        api_key=os.getenv("AGENTARTS_MEMORY_API_KEY"),
    )
    llm_client = OpenAI(
        base_url=os.environ["ANSWER_LLM_BASE_URL"],
        api_key=os.environ["ANSWER_LLM_API_KEY"],
    )

    with open(args.data_path, "r") as f:
        data = json.load(f)
    with open("session_map.json", "r") as f:
        session_map = json.load(f)

    searcher = AgentArtsSearch(
        space_id=space_id,
        client=client,
        llm_client=llm_client,
        model=os.environ["ANSWER_LLM_MODEL"],
        top_k=args.top_k,
    )
    searcher.process_all_questions(
        data=data,
        session_map=session_map,
        output_path=args.output,
        workers=args.search_workers,
        allow_partial=args.allow_partial,
    )


def cmd_eval(args: argparse.Namespace) -> None:
    sys.argv = [
        "evals.py",
        "--input_file", args.input,
        "--output_file", args.output,
        "--judge_workers", str(args.judge_workers),
    ]
    from evals import main
    main()


def cmd_score(args: argparse.Namespace) -> None:
    import subprocess
    subprocess.run(
        [sys.executable, "generate_scores.py", "--input_path", args.input],
        check=True,
    )


def cmd_clean(args: argparse.Namespace) -> None:
    from agentarts.sdk.memory import MemoryClient
    from agentarts.sdk.memory.inner.config import MemoryListFilter

    session_map_path = Path("session_map.json")
    if not session_map_path.exists():
        print("No session_map.json found. Nothing to clean.")
        return

    with open(session_map_path, "r") as f:
        session_map = json.load(f)

    space_id = os.environ["AGENTARTS_MEMORY_SPACE_ID"]
    client = MemoryClient(
        region_name=os.getenv("AGENTARTS_MEMORY_REGION"),
        api_key=os.getenv("AGENTARTS_MEMORY_API_KEY"),
    )

    total_deleted = 0
    for conv_idx, speakers in session_map.items():
        for speaker_key, info in speakers.items():
            sid = info["session_id"]
            logger.info("Cleaning session %s (%s)", sid, speaker_key)
            while True:
                resp = client.list_memories(
                    space_id,
                    limit=100,
                    offset=0,  # Always 0 — deletion shifts offsets
                    filters=MemoryListFilter(session_id=sid),
                )
                if not resp.items:
                    break
                for memory in resp.items:
                    try:
                        client.delete_memory(space_id, memory.id)
                        total_deleted += 1
                    except Exception:
                        logger.warning("Failed to delete memory %s", memory.id)

    logger.info("Deleted %d memories total", total_deleted)
    session_map_path.unlink()
    logger.info("Removed session_map.json")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="AgentArts LOCOMO Benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # add
    p_add = subparsers.add_parser("add", help="Write conversations to AgentArts Memory")
    p_add.add_argument("--data_path", type=str, default="dataset/locomo10.json")
    p_add.add_argument("--max_samples", type=int, default=None)
    p_add.add_argument("--add_workers", type=int, default=5)
    p_add.set_defaults(func=cmd_add)

    # search
    p_search = subparsers.add_parser("search", help="Search memories and generate answers")
    p_search.add_argument("--data_path", type=str, default="dataset/locomo10.json")
    p_search.add_argument("--output", type=str, default="results.json")
    p_search.add_argument("--top_k", type=int, default=30)
    p_search.add_argument("--search_workers", type=int, default=5)
    p_search.add_argument("--allow_partial", action="store_true")
    p_search.set_defaults(func=cmd_search)

    # eval
    p_eval = subparsers.add_parser("eval", help="Evaluate results (BLEU, F1, LLM Judge)")
    p_eval.add_argument("--input", type=str, default="results.json")
    p_eval.add_argument("--output", type=str, default="evals.json")
    p_eval.add_argument("--judge_workers", type=int, default=5)
    p_eval.set_defaults(func=cmd_eval)

    # score
    p_score = subparsers.add_parser("score", help="Aggregate scores by category")
    p_score.add_argument("--input", type=str, default="evals.json")
    p_score.set_defaults(func=cmd_score)

    # clean
    p_clean = subparsers.add_parser("clean", help="Delete memories from previous run")
    p_clean.set_defaults(func=cmd_clean)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

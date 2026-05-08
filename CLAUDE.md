# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository contains three independent projects:

1. **`main.py`** — A demo script using Huawei Cloud **AgentArts Memory** SDK (`agentarts-sdk`) to interact with the AgentArts Memory service (create spaces, sessions, add messages, list/search memories).
2. **`memory-locomo-benchmark/`** — LOCOMO benchmark evaluation for AgentArts Memory, measuring memory retrieval quality with BLEU, F1, and LLM Judge metrics.
3. **`memobase/`** — A forked submodule of [Memobase](https://github.com/memodb-io/memobase), a user profile-based memory system for LLM applications. This includes the client SDK, server, MCP server, and LOCOMO benchmark experiments.

## Commands

### AgentArts Memory demo (root project)

```bash
# Run the demo script
uv run python main.py

# Install dependencies
uv add agentarts-sdk
```

The demo uses environment variables from `.env`. Two usage modes:
- **With AK/SK**: Script creates a new Space automatically (requires `HUAWEICLOUD_SDK_AK` / `HUAWEICLOUD_SDK_SK`)
- **With existing space_id**: Set `AGENTARTS_MEMORY_SPACE_ID` in `.env` to skip Space creation and use data-plane operations directly

### Memobase client SDK

```bash
# From memobase/ directory
cd memobase/src/client
pip install -e .               # Install client SDK in editable mode
pytest tests/                  # Run client tests (requires local server at localhost:8019)
```

Client tests skip automatically if the API server is unreachable (see `conftest.py`).

### AgentArts LOCOMO benchmark (`memory-locomo-benchmark/`)

```bash
cd memory-locomo-benchmark

# Full pipeline (clean → add → search → eval → score)
uv run python run.py clean                          # Delete memories from previous run
uv run python run.py add --max_samples 10            # Write conversations to AgentArts Memory
uv run python run.py search --output results.json    # Search memories & generate answers
uv run python run.py eval --input results.json       # Evaluate (BLEU, F1, LLM Judge)
uv run python run.py score --input evals.json        # Aggregate scores by category
```

Requires `.env` with `AGENTARTS_MEMORY_*`, `ANSWER_LLM_*`, and `JUDGE_LLM_*` variables.

### Memobase LOCOMO benchmark (reference)

```bash
cd memobase/docs/experiments/locomo-benchmark

# Add memories via Memobase
make run-memobase-add
# Search memories
make run-memobase-search
# Evaluate results
python evals.py --input_file results.json --output_file evals.json
# Generate scores
python generate_scores.py --input_path="evals.json"
```

Requires `OPENAI_API_KEY` and `MEMOBASE_API_KEY` in `.env`.

### Memobase server (local development)

```bash
cd memobase/src/server
# See memobase/src/server/readme.md for Docker setup
# Requires: config.yaml (LLM API key, embedding config)
# Local default: http://localhost:8019, api_key="secret"
```

## Architecture

### AgentArts Memory SDK (root project)

The `agentarts-sdk` has two planes:
- **Control plane** (`_ControlPlane`): Space CRUD — requires AK/SK auth, lazy-loaded only when Space management APIs are called
- **Data plane** (`_DataPlane`): Sessions, messages, memories — requires API Key auth, initialized on client creation

Key SDK quirks:
- `MemoryClient` does not support `with` statement for `close()` — `_DataPlane` lacks a `close()` method. Use `try/finally` with conditional cleanup instead.
- `MemorySearchResponse.results` returns `list[dict]` where each dict has structure `{record: {..., strategy_type, content}, score: float}` — not typed objects.
- `MessageBatchResponse` has only `items` field (no `count`) — use `len(result.items)`.
- `MemoryInfo.strategy_type` (not `strategy`).
- Endpoint is resolved via `AGENTARTS_MEMORY_DATA_ENDPOINT` env var, falling back to `https://memory.{region}.huaweicloud-agentarts.com`.

### Memobase (submodule)

**Client** (`memobase/src/client/memobase/`):
- `MemoBaseClient` / `AsyncMemoBaseClient` — main entry points, backed by `httpx`
- `User` — per-user operations (insert blobs, flush buffer, get profile/context)
- `ChatBlob` / `SummaryBlob` — data types for inserting conversation or summary content
- `UserProfile` — structured profile with `topic`, `sub_topic`, `content`

**Server** (`memobase/src/server/api/memobase_server/`):
- FastAPI server with PostgreSQL + Redis
- API layer → Controllers → Database/LLM services
- `controllers/modal/chat/` — LLM-based memory processing (extract, merge, organize, summary)
- `controllers/modal/roleplay/` — proactive topic detection for companion scenarios
- Buffer-based architecture: chats go into a per-user buffer first, then batch-processed by LLM

### AgentArts LOCOMO Benchmark (`memory-locomo-benchmark/`)

Evaluates AgentArts Memory on the LOCOMO dataset using the same metrics infrastructure as Memobase:
- **Pipeline**: `add` (write conversations) → `search` (retrieve memories & generate answers) → `eval` (BLEU/F1/LLM Judge) → `score` (aggregate by category)
- **Dual-perspective sessions**: Each conversation creates two sessions (one per speaker with swapped user/assistant roles)
- **Memory search**: Uses `MemorySearchFilter(query, top_k, session_id)` to retrieve relevant memories per question
- **Answer generation**: OpenAI-compatible LLM (configurable via env vars) generates answers from retrieved memories
- **Scoring**: BLEU-1, token F1, binary LLM Judge (CORRECT/WRONG)
- **API constraints**: Timestamps must be in [2025-01-01, now+1h]; `list_memories` limit max 20

**LOCOMO benchmark** (`memobase/docs/experiments/locomo-benchmark/`):
- Reference implementation evaluating Memobase, mem0, zep, langmem, RAG, OpenAI on the LOCOMO dataset
- Scoring: BLEU + F1 + LLM Judge (gpt-4o comparing predicted vs ground truth)
- Memobase v0.0.37 achieves 75.78% overall (SOTA at time of fork)

## Environment Configuration (.env)

The root `.env` contains AgentArts credentials. The `.gitignore` does NOT currently exclude `.env` — take care not to commit secrets. For Memobase, each experiment directory has its own `.env` requirement.
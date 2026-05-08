# AgentArts Memory LOCOMO Benchmark 设计文档

## 1. 背景

### 1.1 功能简介

- **目标**: 为华为云 AgentArts Memory 服务编写 LOCOMO benchmark 测试脚本，复用 Memobase 的评估基础设施（BLEU、F1、LLM Judge），替换记忆后端为 AgentArts Memory SDK，产出可与 Memobase 75.78% LLM Judge 基线直接对比的评分。
- **背景**: Memobase 已在 LOCOMO 数据集上取得 SOTA 75.78%（LLM Judge），需要用相同数据集和评估流程验证 AgentArts Memory 的四种记忆策略（summary、semantic、user_preference、episodic）的效果。

### 1.2 范围、非目标与痛点

| 项目 | 内容 |
|------|------|
| 范围内 | 记忆写入（add）、记忆检索+答案生成（search）、评估（eval）、评分（score）、清理（clean）五个子命令的完整流水线 |
| 范围外 | Space 创建/管理（需预配置）；AgentArts SDK 本身的 bug 修复；新评测指标的开发 |
| 当前痛点 | AgentArts Memory 无现成 benchmark 脚本，无法量化比较其记忆质量 |
| 成功指标 | 1) 端到端跑通 10 组对话的 LOCOMO 测试；2) 输出与 Memobase 格式一致的 results.json、evals.json；3) 使用 gpt-4o-mini 做 judge 时分数可直接对比 |

### 1.3 用例

| 角色 | 触发条件 | 预期结果 |
|------|---------|---------|
| 开发者 | 执行 `python run.py add` | 对话数据写入 AgentArts Memory，每个 speaker 创建独立 session，记忆提取完成后输出 `session_map.json` |
| 开发者 | 执行 `python run.py search` | 按 session_id 检索记忆、生成答案，输出 `results.json` |
| 开发者 | 执行 `python run.py eval` + `score` | 对 results.json 计算 BLEU/F1/LLM Judge，输出分 category 汇总分数 |
| 开发者 | 执行 `python run.py clean` | 尽力删除上次 run 产生的记忆数据，支持重跑 |

## 2. 概要设计

### 2.0 系统上下文

```mermaid
flowchart TD
    DS[LOCOMO 数据集 locomo10.json] --> ADD[agentarts_add.py]
    ADD --> AM[AgentArts Memory 服务]
    AM --> SEARCH[agentarts_search.py]
    SEARCH --> LLM[答案生成 LLM Qwen/GPT]
    SEARCH --> RES[results.json]
    RES --> EVAL[evals.py]
    EVAL --> JUDGE[LLM Judge gpt-4o-mini]
    EVAL --> EV[evals.json]
    EV --> SCORE[generate_scores.py]
    SCORE --> OUT[终端输出: 分 category 分数]
```

- **特性边界**: 本特性是一个独立的 benchmark 脚本套件，不修改 AgentArts SDK 或 Memobase 源码
- **上游输入**: LOCOMO 数据集（从 GitHub 下载）、AgentArts Memory 服务（预配置 Space）
- **下游依赖**: OpenAI 兼容 LLM（答案生成 + LLM Judge）
- **设计选型**: 复用 Memobase 评估代码（裁剪无用依赖）可最大化结果可比性，最小化开发量

### 2.1 模块拆分

| 模块 | 职责 | 输入 | 输出 |
|------|------|------|------|
| `agentarts_add.py` | 解析对话、创建 session、写入消息、等待记忆提取 | locomo10.json | session_map.json |
| `agentarts_search.py` | 按 session_id 检索记忆、调 LLM 生成答案 | locomo10.json + session_map.json | results.json |
| `evals.py` | 计算 BLEU、F1、LLM Judge | results.json | evals.json |
| `generate_scores.py` | 按 category 聚合分数 | evals.json | 终端输出 |
| `prompts.py` | ANSWER_PROMPT 模板 | N/A | N/A |
| `metrics/utils.py` | BLEU + F1 计算 | 预测/参考文本 | 分数 dict |
| `metrics/llm_judge.py` | LLM 判断正确/错误 | 问题 + 标准答案 + 生成答案 | 0 或 1 |
| `run.py` | CLI 入口，分发子命令 | CLI 参数 | 调用上述模块 |

#### 2.1.1 交互矩阵

| 从 | 到 | 类型 | 协议 | 失败处理 |
|----|----|------|------|---------|
| agentarts_add | AgentArts Memory | 同步 HTTP | SDK `add_messages` / `create_memory_session` | 3 次指数退避重试 + 幂等 key |
| agentarts_add | AgentArts Memory | 同步 HTTP 轮询 | SDK `list_memories` | 超时 5min 标记 partial |
| agentarts_search | AgentArts Memory | 同步 HTTP | SDK `search_memories` | 3 次指数退避重试 |
| agentarts_search | Answer LLM | 同步 HTTP | OpenAI SDK | 3 次退避重试 |
| evals | Judge LLM | 同步 HTTP | OpenAI SDK | 3 次退避重试 |

### 2.2 核心机制（流程模式）

```mermaid
flowchart TD
    A[1. 加载 LOCOMO 数据集] --> B[2. ADD: 创建 session + 写入消息]
    B --> C[3. 等待记忆提取完成]
    C --> D[4. SEARCH: 检索记忆 + 生成答案]
    D --> E[5. EVAL: 计算 BLEU/F1/LLM Judge]
    E --> F[6. SCORE: 按 category 聚合输出]
```

- `1 → 2`: 从 `locomo10.json` 读取对话，每个 conversation 的两个 speaker 各创建一个 AgentArts session（user/assistant 角色互换），逐 segment 调用 `add_messages()` 写入带时间戳的消息。
- `3`: 按 session_id 轮询 `list_memories()`，当 count > 0 且连续两次稳定时判定提取完成；超时则标记 partial。
- `4`: 读取 `session_map.json` 获取 session_id，对每个 QA 用 `search_memories(session_id=...)` 检索两个 speaker 的记忆，拼入 ANSWER_PROMPT 调 LLM 生成答案。
- `5`: 复用 Memobase 评估代码，对每个 QA 计算 BLEU/F1 并调 LLM Judge 评判正确性。
- `6`: pandas groupby category 计算均值，输出终端表格。

### 2.3 目录结构

```text
experiments/locomo-benchmark/
  run.py                        # NEW - CLI 入口
  agentarts_add.py              # NEW - 记忆写入
  agentarts_search.py           # NEW - 记忆检索 + 答案生成
  prompts.py                    # NEW - ANSWER_PROMPT 模板
  evals.py                      # NEW (adapted from memobase)
  generate_scores.py            # NEW (copied from memobase)
  metrics/
    utils.py                    # NEW (pruned from memobase)
    llm_judge.py                # NEW (adapted from memobase)
  dataset/                      # locomo10.json (手动下载)
  Makefile                      # NEW
  .env.example                  # NEW
```

## 3. 数据/API 设计

### 3.1 数据结构

| 实体 | 变更类型 | 字段/规则 | 兼容性 |
|------|---------|----------|--------|
| session_map.json | NEW | `{conv_idx: {speaker_key: {session_id, status}}}` | N/A |
| results.json | NEW | 与 Memobase 格式一致（见 3.2） | 可直接用 Memobase 的 evals.py |
| evals.json | NEW | 与 Memobase 格式一致 | 可直接用 Memobase 的 generate_scores.py |

### 3.2 results.json 单条格式

```text
{
  "question": str,
  "answer": str,               // 标准答案
  "category": int,             // 1=single_hop, 2=temporal, 3=multi_hop, 4=open_domain
  "evidence": list[str],       // 原始数据集字段，透传
  "adversarial_answer": str,   // 原始数据集字段，透传
  "response": str,             // LLM 生成的答案
  "speaker_1_memories": str,   // 格式化的记忆文本
  "speaker_2_memories": str,
  "num_speaker_1_memories": int,
  "num_speaker_2_memories": int,
  "speaker_1_memory_time": float,  // 秒
  "speaker_2_memory_time": float,
  "response_time": float
}
```

### 3.3 session_map.json 格式

```text
{
  "0": {
    "Caroline_0": {"session_id": "uuid-...", "status": "complete"},
    "Michael_0":  {"session_id": "uuid-...", "status": "complete"}
  },
  "1": { ... }
}
```

### 3.4 环境变量

```text
# AgentArts Memory
AGENTARTS_MEMORY_REGION=cn-north-4
AGENTARTS_MEMORY_API_KEY=xxx
AGENTARTS_MEMORY_SPACE_ID=xxx
AGENTARTS_MEMORY_DATA_ENDPOINT=https://memory.cn-north-4.huaweicloud-agentarts.com  # 可选

# 答案生成 LLM（OpenAI 兼容）
# 注意: Memobase 75.78% 基线使用 gpt-4o 做答案生成。
# 使用不同模型时分数仅在同一答案生成 LLM 下可比。
ANSWER_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
ANSWER_LLM_API_KEY=sk-3deefcdf417b4ef49b00a4d7c6135b01
ANSWER_LLM_MODEL=glm-4.7

# LLM Judge（独立配置，保证评分可比性）
# 使用 gpt-4o-mini 做 judge 时与 Memobase 75.78% 直接可比
# 换用其他模型时仅在同一 judge 下可比
JUDGE_LLM_BASE_URL=https://api.openai.com/v1
JUDGE_LLM_API_KEY=xxx
JUDGE_LLM_MODEL=gpt-4o-mini
```

### 3.5 CLI 接口

```text
python run.py add    --data_path dataset/locomo10.json [--max_samples 2] [--add_workers 5]
python run.py search --data_path dataset/locomo10.json --output results.json [--top_k 30] [--search_workers 5] [--allow_partial]
python run.py eval   --input results.json --output evals.json [--judge_workers 5]
python run.py score  --input evals.json
python run.py clean
```

## 4. 详细设计

### 4.1 记忆写入（ADD）

```mermaid
sequenceDiagram
    autonumber
    participant CLI as run.py add
    participant ADD as AgentArtsAdd
    participant SDK as MemoryClient
    participant SVC as AgentArts Memory 服务

    CLI->>ADD: 1. 加载 locomo10.json
    loop 每个 conversation（并发）
        ADD->>SDK: 2. create_memory_session(speaker_a 视角)
        SDK->>SVC: HTTP
        SVC-->>SDK: SessionInfo(id)
        ADD->>SDK: 3. create_memory_session(speaker_b 视角)
        SDK->>SVC: HTTP
        SVC-->>SDK: SessionInfo(id)
        loop 每个 segment
            ADD->>ADD: 4. 构建 TextMessage 列表（角色互换）
            ADD->>SDK: 5. add_messages(timestamp, idempotency_key)
            SDK->>SVC: HTTP
            SVC-->>SDK: MessageBatchResponse
        end
    end
    ADD->>ADD: 6. 保存 session_map.json
    loop 轮询（每 10 秒）
        ADD->>SDK: 7. list_memories(session_id filter)
        SDK->>SVC: HTTP
        SVC-->>SDK: MemoryListResponse(items, total)
    end
    ADD->>ADD: 8. 更新 session_map.json 状态
```

**流程说明:**

1. **加载数据集**: 读取 `locomo10.json`，按 `--max_samples` 截取。
2. **创建 speaker_a session**: `create_memory_session(space_id, actor_id="{speaker_a}_{idx}", assistant_id="{speaker_b}_{idx}")`。actor_id/assistant_id 在 session 级设置，不在 TextMessage 上设置（TextMessage.to_dict() 不序列化这两个字段）。
3. **创建 speaker_b session**: 角色互换 — `actor_id="{speaker_b}_{idx}"`, `assistant_id="{speaker_a}_{idx}"`。
4. **构建消息列表**: speaker_a 视角中，speaker_a 的发言 `role="user"`、speaker_b 的发言 `role="assistant"`；speaker_b 视角反转。每条消息内容前缀 `[YYYY-MM-DD]` 时间戳。如 segment 超过 100 条消息，分批处理。
5. **写入消息**: `client.add_messages(space_id, session_id, msgs, timestamp=segment_ts_ms, idempotency_key=f"{session_id}:{segment_key}:{batch_idx}")`。确定性 key 保证超时重试不会重复写入。
6. **持久化映射**: 保存 `session_map.json`（格式见 3.3）。
7. **等待提取**: 按 session_id 轮询 `list_memories(filters=MemoryListFilter(session_id=sid))`。判定条件：count **> 0** 且连续 2 次稳定。0 不视为稳定（提取可能未启动）。
8. **标记状态**: 全部稳定 → `"complete"`；超时 5 分钟 → `"partial"` 并记录日志。

**失败路径:**
- API 调用失败 → 3 次指数退避重试（1s/2s/4s），429/5xx 尊重 Retry-After
- 单个 conversation 失败 → 记录错误，继续处理其余 conversation
- 提取超时 → 标记 partial，search 阶段默认拒绝继续（除非 `--allow_partial`）

**验收标准:**
- 每个 conversation 产生 2 个 session，session_map.json 记录正确映射
- 每个 session 至少产出 1 条记忆（提取成功）
- 重试不产生重复消息（idempotency_key 生效）

### 4.2 记忆检索与答案生成（SEARCH）

```mermaid
sequenceDiagram
    autonumber
    participant CLI as run.py search
    participant SCH as AgentArtsSearch
    participant SDK as MemoryClient
    participant SVC as AgentArts Memory 服务
    participant LLM as Answer LLM

    CLI->>SCH: 1. 加载数据集 + session_map.json
    SCH->>SCH: 2. 检查 extraction status
    loop 每个 QA（并发，跳过 category=5）
        SCH->>SDK: 3. search_memories(speaker_1 session_id)
        SDK->>SVC: HTTP
        SVC-->>SDK: MemorySearchResponse
        SCH->>SCH: 4. unpack results
        SCH->>SDK: 5. search_memories(speaker_2 session_id)
        SDK->>SVC: HTTP
        SVC-->>SDK: MemorySearchResponse
        SCH->>SCH: 6. 格式化记忆 + 构建 ANSWER_PROMPT
        SCH->>LLM: 7. 调用 LLM 生成答案
        LLM-->>SCH: 答案文本
    end
    SCH->>SCH: 8. 校验 category 计数 + 保存 results.json
```

**流程说明:**

1. **加载**: 读取数据集和 `session_map.json`。
2. **状态检查**: 若任何 session 状态为 `"partial"` 且未传 `--allow_partial`，拒绝继续。
3. **检索 speaker_1 记忆**: `MemorySearchFilter(query=question, top_k=top_k, session_id=speaker_1_session_id)`，不限 strategy_type，检索所有策略。
4. **解包结果**: `MemorySearchResponse.results` 是 `list[{"record": {...}, "score": float}]`。从 `record` 子字典取 `strategy_type`、`content`：
   ```python
   for item in response.results:
       record = item["record"]
       strategy_type = record["strategy_type"]
       content = record["content"]
       score = item["score"]
   ```
   按 score 降序排列，格式化为 `"[{strategy_type}] {content}" (score: {score})`。
5. **检索 speaker_2 记忆**: 同上，使用 speaker_2 的 session_id。
6. **构建 prompt**: 将两个 speaker 的记忆填入 ANSWER_PROMPT 模板。模板包含记忆策略类型图例（semantic=事实知识、episodic=事件、user_preference=偏好、summary=摘要）。
7. **生成答案**: 调用 ANSWER_LLM（OpenAI 兼容），要求 5-6 词以内。
8. **校验+保存**: 统计各 category 问题数，与数据集期望值比对；不一致则告警。保存 results.json。

**失败路径:**
- 记忆检索返回空 → 仍然调 LLM（传入空记忆），记录 warning
- LLM 调用失败 → 3 次重试，最终失败时 response 设为空字符串
- category 计数不匹配 → 输出 warning（可能因错误跳题）

**验收标准:**
- 每个非 category=5 的 QA 均有对应 response
- results.json 格式与 Memobase 一致（含 evidence、adversarial_answer 字段）
- search 范围严格按 session_id 隔离

### 4.3 评估流水线（EVAL + SCORE）

```mermaid
flowchart TD
    A[1. 加载 results.json] --> B[2. 并发处理每个 QA]
    B --> C[3. 计算 BLEU]
    B --> D[4. 计算 F1]
    B --> E[5. LLM Judge 评判]
    C --> F[6. 合并保存 evals.json]
    D --> F
    E --> F
    F --> G[7. pandas groupby category 聚合]
    G --> H[8. 输出分 category 和 overall 分数]
```

**流程说明:**

1. **加载**: 读取 results.json。
2. **并发处理**: `ThreadPoolExecutor(max_workers=judge_workers)`，跳过 category=5。
3. **BLEU**: 使用 NLTK sentence_bleu，4 种 n-gram 权重，Method1 平滑。报告 bleu1。
4. **F1**: token 级 F1 — 小写+去标点后 split，集合交集计算 precision/recall。
5. **LLM Judge**: 使用 JUDGE_LLM 配置（独立于答案生成 LLM），temperature=0.0，JSON 输出，判定 CORRECT(1) 或 WRONG(0)。
6. **保存**: 增量写入 evals.json。
7. **聚合**: pandas DataFrame groupby category，计算 bleu_score/f1_score/llm_score 的 mean。
8. **输出**: 终端打印表格（含 count 列）和 overall 均值。

**失败路径:**
- LLM Judge 调用失败 → 3 次重试，最终失败标记 llm_score=0

**验收标准:**
- evals.json 可直接被 Memobase 的 `generate_scores.py` 消费
- 使用 gpt-4o-mini 做 judge 时分数与 Memobase 可比

### 4.4 清理（CLEAN）

```mermaid
flowchart TD
    A[1. 读取 session_map.json] --> B[2. 遍历每个 session_id]
    B --> C[3. list_memories limit=100 offset=0]
    C --> D{4. 有记忆?}
    D -->|是| E[5. 逐条 delete_memory]
    E --> C
    D -->|否| F[6. 下一个 session]
    F --> B
    B --> G[7. 删除 session_map.json]
```

**流程说明:**

1. **加载映射**: 读取 `session_map.json`。
2. **遍历 session**: 逐个处理。
3. **列举记忆**: `list_memories(space_id, filters=MemoryListFilter(session_id=sid), limit=100)`。始终从 offset=0 开始（因为删除会改变分页偏移）。
4. **判断**: 如果返回 items 非空则继续删除。
5. **删除**: `delete_memory(space_id, memory_id)` 逐条删除。删除完当前批次后回到步骤 3 重新拉取。
6. **下一个 session**: 当前 session 记忆清空后处理下一个。
7. **清理文件**: 删除 `session_map.json`。

**约束**: 这是 best-effort 操作。SDK 不支持 `delete_memory_session()`（该方法不存在），session 本身无法删除。残留 session 不影响后续 run（新 run 创建新 session，search 通过 session_map.json 定位）。

**验收标准:**
- clean 后 `list_memories(session_id=sid)` 对每个旧 session 返回 0 条

## 5. 实现变更

### 5.1 记忆写入（ADD）

> 新建 `agentarts_add.py`：解析 LOCOMO 对话、创建双视角 session、分段写入消息、等待提取。

```python
# NEW: experiments/locomo-benchmark/agentarts_add.py

class AgentArtsAdd:
    def __init__(self, space_id: str, client: MemoryClient):
        # + 存储 space_id、client 引用
        pass

    def process_all_conversations(self, data: list, max_samples: int | None, workers: int):
        # + ThreadPoolExecutor(max_workers=workers) 并发处理
        # + 收集所有 session_id
        # + 调用 wait_for_extraction
        # + 保存 session_map.json
        pass

    def process_conversation(self, item: dict, idx: int) -> dict:
        # + 提取 speaker_a, speaker_b
        # + create_memory_session * 2（角色互换）
        # + 遍历 segment，构建 TextMessage（内容前缀时间戳）
        # + add_messages(timestamp=segment_ts_ms, idempotency_key=f"{session_id}:{seg}:{batch}")
        # + segment > 100 条时分批
        pass

    def wait_for_extraction(self, session_ids: list[str], timeout: int = 300) -> dict:
        # + 每 10 秒轮询 list_memories(MemoryListFilter(session_id=sid))
        # + count > 0 且连续 2 次稳定 → complete
        # + 0 不视为稳定
        # + 超时 → partial
        pass
```

### 5.2 记忆检索与答案生成（SEARCH）

> 新建 `agentarts_search.py`：按 session_id 检索记忆、调 LLM 生成答案、校验 category 计数。

```python
# NEW: experiments/locomo-benchmark/agentarts_search.py

class AgentArtsSearch:
    def __init__(self, space_id: str, client: MemoryClient, llm_client: OpenAI,
                 model: str, top_k: int = 30):
        # + 加载 session_map.json
        # + 检查 extraction status（partial 时 raise 除非 allow_partial）
        pass

    def process_all_questions(self, data: list, output_path: str, workers: int):
        # + ThreadPoolExecutor(max_workers=workers) 并发
        # + 增量保存 results.json
        # + 最终校验 category 计数
        pass

    def answer_question(self, speaker_1_id: str, speaker_2_id: str,
                        question: str, answer: str, category: int) -> dict:
        # + search_memories(MemorySearchFilter(query=question, top_k=top_k,
        #     session_id=speaker_1_session_id))
        # + unpack: item["record"]["strategy_type"], item["record"]["content"], item["score"]
        # + 同样检索 speaker_2
        # + 构建 ANSWER_PROMPT，调 LLM
        # + 返回 result dict（含 evidence, adversarial_answer 透传字段）
        pass

    def _format_memories(self, response: MemorySearchResponse) -> tuple[str, int]:
        # + 排序 by score desc
        # + 格式: "[{strategy_type}] {content}" (score: {score})
        pass
```

### 5.3 评估流水线（EVAL + SCORE）

> 从 Memobase 复制并裁剪 `evals.py`、`generate_scores.py`、`metrics/`。

```python
# NEW: experiments/locomo-benchmark/metrics/utils.py (pruned from memobase)
# - 删除 rouge_score, bert_score, sentence_transformers, meteor_score 的 import
# - 删除 calculate_rouge_scores, calculate_bert_scores,
#   calculate_meteor_score, calculate_sentence_similarity 函数
# + 保留: calculate_metrics (exact_match + f1), calculate_bleu_scores
```

```python
# NEW: experiments/locomo-benchmark/metrics/llm_judge.py (adapted from memobase)
# ~ 硬编码 OpenAI client -> 使用 JUDGE_LLM_BASE_URL / JUDGE_LLM_API_KEY / JUDGE_LLM_MODEL
# ~ 硬编码 model="gpt-4o-mini" -> 使用 JUDGE_LLM_MODEL 环境变量
```

```python
# NEW: experiments/locomo-benchmark/evals.py (adapted from memobase)
# ~ max_workers=10 -> 使用 --judge_workers CLI 参数，默认 5
# + 其余逻辑不变：ThreadPoolExecutor 并发计算 BLEU/F1/LLM Judge
```

```python
# NEW: experiments/locomo-benchmark/generate_scores.py (copied from memobase)
# 无修改，直接复制
```

### 5.4 清理（CLEAN）

> 在 `run.py` 中实现 clean 子命令。

```python
# MODIFIED: experiments/locomo-benchmark/run.py

def cmd_clean(args):
    # + 读取 session_map.json
    # + with MemoryClient(...) as client:
    #     + 遍历每个 session_id
    #     + loop: list_memories(limit=100, offset=0, filters=MemoryListFilter(session_id=sid))
    #     +   逐条 delete_memory(space_id, memory_id)
    #     +   items 为空时 break（删除改变 offset，始终从 0 开始）
    # + 删除 session_map.json
    pass
```

### 5.5 CLI 入口与 Prompt 模板

> 新建 `run.py`（CLI）和 `prompts.py`（ANSWER_PROMPT）。

```python
# NEW: experiments/locomo-benchmark/run.py

# + argparse 5 个子命令: add, search, eval, score, clean
# + 公共参数: --data_path (default: dataset/locomo10.json)
# + add: --max_samples, --add_workers (default 5)
# + search: --output, --top_k (default 30), --search_workers (default 5), --allow_partial
# + eval: --input, --output, --judge_workers (default 5)
# + score: --input
# + clean: 无额外参数
```

```python
# NEW: experiments/locomo-benchmark/prompts.py

ANSWER_PROMPT = """..."""
# ~ 基于 Memobase 的 ANSWER_PROMPT 模板
# + 增加记忆策略类型图例:
#   [semantic] = 事实知识和概念
#   [episodic] = 带时空上下文的事件
#   [user_preference] = 用户习惯和偏好
#   [summary] = 压缩的对话摘要
# + 模板变量: {speaker_1_user_id}, {speaker_1_memories},
#   {speaker_2_user_id}, {speaker_2_memories}, {question}
```

## 6. 实施计划

### Phase 1: 基础设施
> 目标: 搭建项目骨架和评估管线

| 任务 | 优先级 | 描述 |
|------|--------|------|
| 1.1 初始化目录结构 + pyproject.toml 依赖 | P0 | 创建 experiments/locomo-benchmark/，添加 openai、nltk、numpy、pandas、tqdm 依赖 |
| 1.2 下载 LOCOMO 数据集 | P0 | 从 snap-research/locomo GitHub 下载 locomo10.json 到 dataset/ |
| 1.3 复制并裁剪评估代码 | P0 | 从 Memobase 复制 evals.py、generate_scores.py、metrics/；裁剪 utils.py 无用依赖；改造 llm_judge.py 使用 JUDGE_LLM_* 配置 |
| 1.4 创建 .env.example 和 Makefile | P1 | 环境变量模板 + make 快捷命令 |

### Phase 2: 核心功能
> 依赖: Phase 1

| 任务 | 优先级 | 描述 |
|------|--------|------|
| 2.1 实现 agentarts_add.py | P0 | session 创建、消息写入（含分批+幂等key+时间戳）、提取等待、session_map.json 持久化 |
| 2.2 实现 prompts.py | P0 | ANSWER_PROMPT 模板（基于 Memobase 版本 + 策略类型图例） |
| 2.3 实现 agentarts_search.py | P0 | 按 session_id 检索、response 解包、格式化记忆、调 LLM 生成答案、category 计数校验 |
| 2.4 实现 run.py | P0 | CLI 入口，5 个子命令分发 |
| 2.5 实现 clean 子命令 | P1 | 分页列举+逐条删除记忆，best-effort |

### Phase 3: 验证
> 依赖: Phase 2

| 任务 | 优先级 | 描述 |
|------|--------|------|
| 3.1 Smoke test（1 个对话） | P0 | 跑通 add → search → eval → score 全流程，验证 JSON 格式 |
| 3.2 Small benchmark（2 个对话） | P0 | 验证并发处理、category 计数、评分管线完整性 |
| 3.3 Full benchmark（10 个对话） | P1 | 完整跑通，产出最终分数与 Memobase 对比 |

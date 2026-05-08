"""
华为云 AgentArts Memory 服务演示脚本

功能：
1. 创建记忆空间 (Space) — 需要 AK/SK
2. 创建会话 (Session)
3. 添加对话消息
4. 查询记忆列表
5. 搜索记忆
6. 清理资源（可选）

使用前请确保：
- 已安装 agentarts-sdk: pip install agentarts-sdk
- 已配置 .env 文件中的环境变量
"""

import os
import time
import logging

from dotenv import load_dotenv

from agentarts.sdk.memory import MemoryClient
from agentarts.sdk.memory.inner.config import (
    MemorySearchFilter,
    TextMessage,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

API_KEY = os.environ["HUAWEICLOUD_SDK_MEMORY_API_KEY"]
DATA_ENDPOINT = os.environ.get(
    "AGENTARTS_MEMORY_DATA_ENDPOINT",
    "https://memory.cn-southwest-2.huaweicloud-agentarts.com",
)
REGION = os.environ.get("AGENTARTS_REGION", "cn-southwest-2")


def step_create_space(client: MemoryClient) -> tuple[str, str]:
    """步骤1: 创建记忆空间"""
    logger.info("=== 步骤1: 创建记忆空间 ===")

    space = client.create_space(
        name="demo-memory-space",
        description="AgentArts Memory 服务演示空间",
        message_ttl_hours=168,
        memory_strategies_builtin=["semantic", "episodic", "user_preference"],
        memory_extract_idle_seconds=30,
        public_access_enable=True,
    )

    logger.info(f"空间创建成功!")
    logger.info(f"  Space ID: {space.id}")
    logger.info(f"  Space Name: {space.name}")
    logger.info(f"  API Key: {space.api_key}")
    logger.info(f"  TTL: {space.message_ttl_hours}h")
    logger.info(f"  Strategies: {space.memory_strategies_builtin}")

    if space.api_key:
        logger.info("  (API Key 仅显示一次，请妥善保存!)")

    return space.id, space.api_key or API_KEY


def step_create_session(client: MemoryClient, space_id: str) -> str:
    """步骤2: 创建会话"""
    logger.info("\n=== 步骤2: 创建会话 ===")

    session = client.create_memory_session(
        space_id=space_id,
        actor_id="user-001",
        assistant_id="assistant-001",
    )

    logger.info(f"会话创建成功!")
    logger.info(f"  Session ID: {session.id}")

    return session.id


def step_add_messages(
    client: MemoryClient,
    space_id: str,
    session_id: str,
) -> None:
    """步骤3: 添加对话消息"""
    logger.info("\n=== 步骤3: 添加对话消息 ===")

    messages = [
        TextMessage(
            role="user",
            content="你好，我想了解机器学习的基础知识",
            actor_id="user-001",
        ),
        TextMessage(
            role="assistant",
            content="机器学习是人工智能的一个分支，主要研究如何让计算机从数据中学习规律。它包括监督学习、无监督学习和强化学习等主要类型。",
            actor_id="assistant-001",
            assistant_id="assistant-001",
        ),
        TextMessage(
            role="user",
            content="监督学习和无监督学习有什么区别？",
            actor_id="user-001",
        ),
        TextMessage(
            role="assistant",
            content="监督学习使用带标签的训练数据，模型学习输入到输出的映射关系；无监督学习则使用无标签数据，模型自行发现数据中的结构和模式。",
            actor_id="assistant-001",
            assistant_id="assistant-001",
        ),
        TextMessage(
            role="user",
            content="我比较喜欢通过实际项目来学习，不太喜欢纯理论学习",
            actor_id="user-001",
        ),
        TextMessage(
            role="assistant",
            content="那很适合项目驱动的学习方式！推荐从 Kaggle 竞赛开始，边做边学效果更好。",
            actor_id="assistant-001",
            assistant_id="assistant-001",
        ),
    ]

    result = client.add_messages(
        space_id=space_id,
        session_id=session_id,
        messages=messages,
    )

    logger.info(f"消息添加成功! 共 {len(result.items)} 条消息")
    for item in result.items:
        logger.info(f"  [{item.role}] ID: {item.id}")


def step_wait_for_extraction() -> None:
    """步骤4: 等待记忆系统处理"""
    logger.info("\n=== 步骤4: 等待记忆系统处理 ===")
    logger.info("等待 35 秒，让记忆提取策略处理消息...")
    time.sleep(35)
    logger.info("等待完成")


def step_list_memories(client: MemoryClient, space_id: str) -> None:
    """步骤5: 查询记忆列表"""
    logger.info("\n=== 步骤5: 查询记忆列表 ===")

    memories = client.list_memories(space_id=space_id, limit=10)
    logger.info(f"发现 {memories.total} 条记忆")

    for mem in memories.items:
        content_preview = mem.content[:80] if mem.content else "N/A"
        suffix = "..." if mem.content and len(mem.content) > 80 else ""
        logger.info(f"  [{mem.strategy_type}] {content_preview}{suffix}")


def step_search_memories(client: MemoryClient, space_id: str) -> None:
    """步骤6: 搜索记忆"""
    logger.info("\n=== 步骤6: 搜索记忆 ===")

    search_filter = MemorySearchFilter(query="机器学习", top_k=3)
    results = client.search_memories(space_id=space_id, filters=search_filter)

    logger.info(f"搜索 '机器学习': 找到 {len(results.results)} 条相关记忆")
    for r in results.results:
        record = r.get("record", {})
        score = r.get("score", 0)
        strategy_type = record.get("strategy_type", "N/A")
        content = record.get("content", "")
        preview = content[:100] if content else "N/A"
        logger.info(f"  [score={score:.2f}] [{strategy_type}] {preview}")

    preference_filter = MemorySearchFilter(
        query="学习偏好",
        top_k=3,
        strategy_type="user_preference",
    )
    pref_results = client.search_memories(space_id=space_id, filters=preference_filter)

    logger.info(f"\n搜索 '学习偏好' (user_preference): 找到 {len(pref_results.results)} 条")
    for r in pref_results.results:
        record = r.get("record", {})
        score = r.get("score", 0)
        content = record.get("content", "")
        preview = content[:100] if content else "N/A"
        logger.info(f"  [score={score:.2f}] {preview}")


def step_cleanup(client: MemoryClient, space_id: str) -> None:
    """步骤7: 清理资源（可选）"""
    logger.info("\n=== 步骤7: 清理资源 ===")
    logger.info(f"空间 {space_id} 保留（如需删除请取消注释 delete_space）")
    # client.delete_space(space_id)


def main() -> None:
    os.environ["AGENTARTS_MEMORY_DATA_ENDPOINT"] = DATA_ENDPOINT
    os.environ["HUAWEICLOUD_SDK_MEMORY_API_KEY"] = API_KEY

    ak = os.environ.get("HUAWEICLOUD_SDK_AK")
    sk = os.environ.get("HUAWEICLOUD_SDK_SK")

    existing_space_id = os.environ.get("AGENTARTS_MEMORY_SPACE_ID")

    client = MemoryClient(region_name=REGION, api_key=API_KEY)
    try:
        logger.info(f"MemoryClient 初始化成功 (region={REGION})")

        if existing_space_id:
            space_id = existing_space_id
            logger.info(f"使用已有空间: {space_id}")
        else:
            if not ak or not sk:
                logger.error("无法创建新空间: 缺少 AK/SK")
                logger.info("请在 .env 中配置 HUAWEICLOUD_SDK_AK / HUAWEICLOUD_SDK_SK")
                logger.info("或设置 AGENTARTS_MEMORY_SPACE_ID 使用已有空间")
                return
            space_id, new_api_key = step_create_space(client)
            os.environ["HUAWEICLOUD_SDK_MEMORY_API_KEY"] = new_api_key

        session_id = step_create_session(client, space_id)
        step_add_messages(client, space_id, session_id)
        step_wait_for_extraction()
        step_list_memories(client, space_id)
        step_search_memories(client, space_id)
        step_cleanup(client, space_id)
    finally:
        if client._control_plane is not None:
            client._control_plane.close()
        if hasattr(client._data_plane, "close"):
            client._data_plane.close()

    logger.info("\n=== 演示完成 ===")


if __name__ == "__main__":
    main()
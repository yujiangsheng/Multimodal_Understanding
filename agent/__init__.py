"""
agent — 多模态理解智能体核心包

提供基于 Qwen3-VL 大模型的多模态理解能力，包括：
- 图像 + 文本的跨模态对话推理
- 基于向量检索的长期记忆系统
- RAG 文档索引与语义检索
- 自动工具调用（Web 搜索、记忆存取、知识库查询）

Typical usage::

    from agent import MultimodalAgent

    bot = MultimodalAgent()
    reply = bot.chat("这张图片里有什么？", ["photo.jpg"])
"""

from .core import MultimodalAgent

__all__ = ["MultimodalAgent"]

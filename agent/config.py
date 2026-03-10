"""
应用全局配置

所有可调参数集中在此处管理。运行时可通过环境变量覆盖模型相关配置，
其余参数直接在此文件中修改即可。

环境变量:
    MM_MODEL        — 聊天/视觉模型名称  (默认 qwen3-vl:30b)
    MM_EMBED_MODEL  — 嵌入向量模型名称   (默认 qwen2.5:7b-instruct)
    OLLAMA_HOST     — Ollama 服务地址    (默认 http://localhost:11434)
"""

import os

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  模型配置 — 通过环境变量注入，方便不同环境部署
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MODEL_NAME = os.environ.get("MM_MODEL", "qwen3-vl:30b")
EMBEDDING_MODEL = os.environ.get("MM_EMBED_MODEL", "qwen2.5:7b-instruct")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  目录结构 — 数据目录自动创建
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
KNOWLEDGE_DIR = os.path.join(DATA_DIR, "knowledge_base")  # RAG 索引持久化目录
MEMORY_DIR = os.path.join(DATA_DIR, "memory")              # 记忆 JSON 持久化目录

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  记忆系统参数
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MAX_CONVERSATION_HISTORY = 50   # 对话历史最大保留条数（超出后 FIFO 丢弃）
MAX_CONTEXT_MESSAGES = 10       # 每次调用 LLM 时传入的最近 N 条上下文

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  RAG (检索增强生成) 参数
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CHUNK_SIZE = 500                # 文档分块字符数
CHUNK_OVERLAP = 50              # 相邻分块重叠字符数（保证语义连续性）

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Web 搜索参数
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MAX_SEARCH_RESULTS = 5          # DuckDuckGo 搜索返回最大条目数

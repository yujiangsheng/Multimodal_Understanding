"""
工具定义与执行器

本模块包含两个核心部分：

1. **TOOLS** — OpenAI 兼容的函数调用 JSON Schema 列表，
   Ollama 在发现需要外部信息时会自动返回 tool_calls。

2. **ToolExecutor** — 工具路由器，根据 tool name 将调用分派到
   对应的后端（WebSearch / MemoryManager / RAGSystem）。

当前支持的工具：
- ``web_search``          — 联网搜索
- ``recall_memory``       — 检索记忆
- ``save_memory``         — 存储记忆
- ``search_knowledge_base`` — 检索知识库
- ``index_document``      — 索引文档
- ``fetch_webpage``       — 抓取网页
"""

import os
from typing import Dict, Any

from .memory import MemoryManager
from .rag import RAGSystem
from .search import WebSearch

# ━━ 工具 JSON Schema 定义 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 以下 Schema 会传给 Ollama，模型会根据上下文决定是否调用以及传什么参数。────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current / factual information. "
                "Use when you need up-to-date data, facts, or anything "
                "outside your training knowledge."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": (
                "Search through past conversations, previously analysed images, "
                "and stored knowledge. Use when the user references something "
                "discussed earlier or you need historical context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to search for in memory",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": (
                "Save important information to long-term memory for future recall. "
                "Use for key facts, user preferences, or important conclusions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Information to remember",
                    },
                    "source": {
                        "type": "string",
                        "description": "Origin of the information (e.g. 'user', 'web')",
                    },
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search through documents indexed in the knowledge base. "
                "Use when looking for specific information from loaded documents."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "index_document",
            "description": (
                "Index a document file into the knowledge base for later retrieval."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the document to index",
                    }
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": (
                "Fetch and extract text from a specific URL. "
                "Use when you need detailed content from a web page."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to fetch",
                    }
                },
                "required": ["url"],
            },
        },
    },
]


# ━━ 工具执行器 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ToolExecutor:
    """工具调用路由器，根据工具名称分派到对应后端并返回字符串结果。

    设计说明：
    - 所有工具处理函数统一返回字符串，方便直接作为 tool 角色消息发回 LLM
    - 内部异常会被捕获并转为可读错误消息，不会导致崩溃
    """

    def __init__(self, memory: MemoryManager, rag: RAGSystem,
                 web_search: WebSearch):
        self.memory = memory
        self.rag = rag
        self.web = web_search

    def execute(self, name: str, arguments: Dict[str, Any]) -> str:
        """执行指定工具，返回字符串结果（包括错误情况）。"""
        dispatch = {
            "web_search": self._web_search,
            "recall_memory": self._recall_memory,
            "save_memory": self._save_memory,
            "search_knowledge_base": self._search_kb,
            "index_document": self._index_doc,
            "fetch_webpage": self._fetch_page,
        }
        handler = dispatch.get(name)
        if handler is None:
            return f"Unknown tool: {name}"
        try:
            return handler(**arguments)
        except Exception as e:
            return f"Tool error ({name}): {e}"

    # ━━ 各工具处理函数 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _web_search(self, query: str) -> str:
        """联网搜索并格式化结果为 Markdown。"""
        results = self.web.search(query)
        if not results:
            return "No results found."
        parts = []
        for r in results:
            parts.append(f"**{r['title']}**\n{r['snippet']}\nURL: {r['url']}")
        return "\n\n".join(parts)

    def _recall_memory(self, query: str) -> str:
        """检索记忆中的相关内容。"""
        results = self.memory.search_memory(query)
        if not results:
            return "No relevant memories found."
        parts = []
        for r in results:
            prefix = f"[{r['type']}]"
            if r["type"] == "image":
                prefix += f" (image: {r.get('image_path', '?')})"
            parts.append(f"{prefix} {r['content']}")
        return "\n\n".join(parts)

    def _save_memory(self, content: str, source: str = "user") -> str:
        """将重要信息存入长期记忆。"""
        self.memory.add_knowledge(content, source)
        self.memory.save()
        return f"Remembered: {content[:120]}…"

    def _search_kb(self, query: str) -> str:
        """检索 RAG 知识库中的相关文档分块。"""
        results = self.rag.search(query)
        if not results:
            return "No relevant documents found in knowledge base."
        parts = []
        for r in results:
            fname = os.path.basename(r["file"]) if r["file"] else "?"
            parts.append(f"[{fname} §{r['chunk_index']}]\n{r['content']}")
        return "\n\n---\n\n".join(parts)

    def _index_doc(self, file_path: str) -> str:
        """索引文档到知识库。"""
        return self.rag.index_document(file_path)

    def _fetch_page(self, url: str) -> str:
        """抓取网页并提取文本内容。"""
        return self.web.fetch_page(url)

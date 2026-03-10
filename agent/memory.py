"""
跨模态记忆系统 — 基于向量语义检索的长期记忆

本模块实现了两层记忆架构：

1. **短期记忆**：对话历史列表（FIFO 固定窗口）
2. **长期记忆**：基于向量存储的语义检索
   - 知识存储（knowledge_store）— 存储重要事实、结论、用户偏好
   - 图像存储（image_store）— 存储图像分析结果与描述

所有记忆通过 Ollama Embedding 模型生成向量，使用余弦相似度进行语义检索，
并辅以关键词匹配作为回退机制。全部数据持久化到 ``data/memory/memory.json``。
"""

import os
import json
import time
import hashlib
from typing import List, Dict, Optional, Any, Tuple

import ollama as _ollama

from .config import MEMORY_DIR, EMBEDDING_MODEL, MAX_CONVERSATION_HISTORY


# ━━ 工具函数 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """纯 Python 实现的余弦相似度计算（无需 numpy 依赖）。

    用于向量存储的语义检索，返回值范围 [-1, 1]，越接近 1 表示越相似。
    """
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return dot / (norm_a * norm_b)


# ━━ 嵌入向量服务 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class EmbeddingService:
    """通过 Ollama 生成文本嵌入向量。

    内建哈希缓存，相同文本不会重复请求模型，显著提升检索性能。
    文本会截断到 2000 字符以避免过大请求。
    """

    def __init__(self, model: str = EMBEDDING_MODEL):
        self.model = model
        self._cache: Dict[str, List[float]] = {}

    def embed(self, text: str) -> Optional[List[float]]:
        """为给定文本生成嵌入向量，返回浮点数列表或 None（当服务不可用时）。"""
        text = text[:2000]  # truncate to avoid huge requests
        cache_key = hashlib.md5(text.encode("utf-8")).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]
        try:
            result = _ollama.embed(model=self.model, input=text)
            embedding = result.get("embeddings", [[]])[0] if isinstance(result, dict) else result.embeddings[0]
            self._cache[cache_key] = embedding
            return embedding
        except Exception:
            return None


# ━━ 轻量级向量存储 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class VectorStore:
    """轻量级内存向量存储，支持余弦相似度 top-K 检索。

    每条数据包含：文本内容、元数据、嵌入向量、时间戳。
    支持序列化 / 反序列化以实现持久化。
    """

    def __init__(self):
        self.entries: List[Dict[str, Any]] = []

    def add(self, content: str, metadata: Optional[Dict] = None,
            embedding: Optional[List[float]] = None):
        """添加一条数据到向量存储中。"""
        self.entries.append({
            "content": content,
            "metadata": metadata or {},
            "embedding": embedding,
            "timestamp": time.time(),
        })

    def search(self, query_embedding: List[float],
               top_k: int = 5) -> List[Tuple[float, Dict]]:
        """按余弦相似度检索 top-K 最相似条目，返回 [(score, entry), ...]。"""
        if not self.entries or query_embedding is None:
            return []
        scored = []
        for entry in self.entries:
            emb = entry.get("embedding")
            if emb is not None:
                sim = _cosine_similarity(query_embedding, emb)
                scored.append((sim, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    # ━━ 序列化 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    def to_list(self) -> List[Dict]:
        """将存储内容导出为可 JSON 序列化的列表。"""
        out = []
        for e in self.entries:
            d = {k: v for k, v in e.items()}
            # embeddings are already plain lists
            out.append(d)
        return out

    def from_list(self, data: List[Dict]):
        """从列表恢复向量存储的内容。"""
        self.entries = data


# ━━ 记忆管理器 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class MemoryManager:
    """统一管理短期对话历史和长期语义记忆。

    短期记忆：维护最近 N 条对话消息（FIFO）
    长期记忆：基于嵌入向量的语义检索，分为知识存储和图像存储

    全部数据持久化到 JSON 文件，重启后自动加载。
    """

    def __init__(self, memory_dir: str = MEMORY_DIR):
        self.memory_dir = memory_dir
        os.makedirs(memory_dir, exist_ok=True)

        self.embedding_service = EmbeddingService()

        # Short-term: conversation turns
        self.conversation_history: List[Dict] = []

        # Long-term: vector stores
        self.knowledge_store = VectorStore()
        self.image_store = VectorStore()

        # Quick lookup: image_path → description
        self.image_descriptions: Dict[str, str] = {}

        self._load()

    # ━━ 公开 API ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def add_message(self, role: str, content: str,
                    images: Optional[List[str]] = None):
        """记录一条对话消息，超出窗口大小时自动丢弃最早消息。"""
        msg: Dict[str, Any] = {
            "role": role,
            "content": content,
            "timestamp": time.time(),
        }
        if images:
            msg["images"] = images
        self.conversation_history.append(msg)
        if len(self.conversation_history) > MAX_CONVERSATION_HISTORY:
            self.conversation_history = self.conversation_history[-MAX_CONVERSATION_HISTORY:]

    def add_image_memory(self, image_path: str, description: str):
        """存储图像分析结果到长期记忆，同时维护快速查找索引。"""
        self.image_descriptions[image_path] = description
        embedding = self.embedding_service.embed(description)
        self.image_store.add(
            content=description,
            metadata={"image_path": image_path, "type": "image"},
            embedding=embedding,
        )

    def add_knowledge(self, content: str, source: str = "conversation"):
        """将重要信息存入知识存储，可用于后续语义检索。"""
        embedding = self.embedding_service.embed(content)
        self.knowledge_store.add(
            content=content,
            metadata={"source": source, "type": "knowledge"},
            embedding=embedding,
        )

    def search_memory(self, query: str, top_k: int = 5) -> List[Dict]:
        """综合语义检索 + 关键词回退，搜索记忆中的相关内容。

        检索策略：
        1. 向量检索知识存储和图像存储
        2. 关键词匹配对话历史（作为回退）
        3. 按相似度得分排序并去重
        """
        query_emb = self.embedding_service.embed(query)
        results: List[Dict] = []

        if query_emb:
            for score, entry in self.knowledge_store.search(query_emb, top_k):
                results.append({
                    "content": entry["content"],
                    "type": entry["metadata"].get("type", "knowledge"),
                    "source": entry["metadata"].get("source", ""),
                    "score": score,
                })
            for score, entry in self.image_store.search(query_emb, top_k):
                results.append({
                    "content": entry["content"],
                    "type": "image",
                    "image_path": entry["metadata"].get("image_path", ""),
                    "score": score,
                })

        # Keyword fallback in conversation history
        q_lower = query.lower()
        for msg in reversed(self.conversation_history):
            if q_lower in msg.get("content", "").lower():
                results.append({
                    "content": msg["content"][:500],
                    "type": "conversation",
                    "source": msg["role"],
                    "score": 0.5,
                })
                if len(results) >= top_k * 3:
                    break

        results.sort(key=lambda x: x["score"], reverse=True)
        seen = set()
        deduped = []
        for r in results:
            key = r["content"][:120]
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        return deduped[:top_k]

    def get_recent_history(self, n: Optional[int] = None) -> List[Dict]:
        """获取最近 n 条对话历史，n=None 时返回全部。"""
        if n is None:
            return list(self.conversation_history)
        return list(self.conversation_history[-n:])

    def get_image_description(self, image_path: str) -> Optional[str]:
        """查找某张图像的已有描述，若未记录返回 None。"""
        return self.image_descriptions.get(image_path)

    def get_stats(self) -> Dict[str, int]:
        """返回记忆系统的统计信息概览。"""
        return {
            "conversation_messages": len(self.conversation_history),
            "knowledge_entries": len(self.knowledge_store.entries),
            "image_memories": len(self.image_store.entries),
            "tracked_images": len(self.image_descriptions),
        }

    # ━━ 持久化 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def save(self):
        """将所有记忆数据持久化到 memory.json。"""
        data = {
            "conversation_history": self.conversation_history,
            "knowledge_store": self.knowledge_store.to_list(),
            "image_store": self.image_store.to_list(),
            "image_descriptions": self.image_descriptions,
        }
        path = os.path.join(self.memory_dir, "memory.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _load(self):
        path = os.path.join(self.memory_dir, "memory.json")
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.conversation_history = data.get("conversation_history", [])
            self.knowledge_store.from_list(data.get("knowledge_store", []))
            self.image_store.from_list(data.get("image_store", []))
            self.image_descriptions = data.get("image_descriptions", {})
        except Exception:
            pass  # start fresh on corruption

    def clear(self):
        """清除所有记忆（包括短期和长期）并刷新磁盘。"""
        self.conversation_history = []
        self.knowledge_store = VectorStore()
        self.image_store = VectorStore()
        self.image_descriptions = {}
        self.save()

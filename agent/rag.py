"""
RAG（检索增强生成）系统

提供文档索引与语义检索能力：

1. **索引阶段**：读取文档 → 滑动窗口分块 → 向量化 → 存入 VectorStore
2. **检索阶段**：查询向量化 → 余弦相似度 top-K → 返回相关分块

支持的文档格式：txt, md, py, json, csv, html, pdf（需 PyPDF2）
索引数据持久化到 ``data/knowledge_base/index.json``。
"""

import os
import json
from typing import List, Dict

from .config import KNOWLEDGE_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from .memory import VectorStore, EmbeddingService


class RAGSystem:
    """文档索引与语义检索引擎。

    Attributes:
        knowledge_dir: 索引数据持久化目录
        embedding_service: 嵌入向量服务实例
        vector_store: 向量存储实例
        indexed_files: 已索引文件路径 → 分块数量的映射
    """

    def __init__(self, knowledge_dir: str = KNOWLEDGE_DIR):
        self.knowledge_dir = knowledge_dir
        os.makedirs(knowledge_dir, exist_ok=True)

        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        self.indexed_files: Dict[str, int] = {}  # path → chunk count

        self._load_index()

    # ━━ 公开 API ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def index_document(self, file_path: str) -> str:
        """将文档分块并向量化后存入索引。

        Args:
            file_path: 文档文件的路径（支持 txt/md/py/json/csv/html/pdf）

        Returns:
            索引结果描述字符串
        """
        abs_path = os.path.abspath(file_path)
        if not os.path.exists(abs_path):
            return f"File not found: {file_path}"

        content = self._read_file(abs_path)
        if content.startswith("[Error"):
            return content

        chunks = self._chunk_text(content)
        if not chunks:
            return f"No content to index from: {file_path}"

        for i, chunk in enumerate(chunks):
            embedding = self.embedding_service.embed(chunk)
            self.vector_store.add(
                content=chunk,
                metadata={
                    "file_path": abs_path,
                    "chunk_index": i,
                    "type": "document",
                },
                embedding=embedding,
            )

        self.indexed_files[abs_path] = len(chunks)
        self._save_index()
        return f"Indexed {len(chunks)} chunks from {os.path.basename(file_path)}"

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """语义检索知识库中的相关分块。

        Returns:
            包含 content, file, chunk_index, score 的字典列表
        """
        query_emb = self.embedding_service.embed(query)
        if not query_emb:
            return []
        results = self.vector_store.search(query_emb, top_k=top_k)
        return [
            {
                "content": entry["content"],
                "file": entry["metadata"].get("file_path", ""),
                "chunk_index": entry["metadata"].get("chunk_index", 0),
                "score": score,
            }
            for score, entry in results
        ]

    def list_documents(self) -> List[Dict]:
        """列出所有已索引的文档及其分块数。"""
        return [
            {"file": p, "chunks": c} for p, c in self.indexed_files.items()
        ]

    # ━━ 内部方法 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
                    overlap: int = CHUNK_OVERLAP) -> List[str]:
        """将文本按滑动窗口分块，相邻分块有 overlap 字符重叠。"""
        chunks: List[str] = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - overlap
        return chunks

    @staticmethod
    def _read_file(file_path: str) -> str:
        """读取文档文件内容，PDF 需要安装 PyPDF2，其他格式以 UTF-8 文本读取。"""
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".pdf":
                try:
                    import PyPDF2
                    with open(file_path, "rb") as f:
                        reader = PyPDF2.PdfReader(f)
                        return "\n".join(
                            page.extract_text() or "" for page in reader.pages
                        )
                except ImportError:
                    return "[Error: PDF support requires PyPDF2 – pip install PyPDF2]"
            # All other text-ish files
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except Exception as e:
            return f"[Error reading file: {e}]"

    # ━━ 持久化 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _save_index(self):
        """将索引数据持久化到 knowledge_base/index.json。"""
        path = os.path.join(self.knowledge_dir, "index.json")
        data = {
            "indexed_files": self.indexed_files,
            "vector_store": self.vector_store.to_list(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def _load_index(self):
        path = os.path.join(self.knowledge_dir, "index.json")
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.indexed_files = data.get("indexed_files", {})
            self.vector_store.from_list(data.get("vector_store", []))
        except Exception:
            pass

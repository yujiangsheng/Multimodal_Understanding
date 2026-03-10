# agent 模块 — 多模态理解智能体核心

本目录包含智能体的全部核心逻辑，各模块职责如下：

## 模块说明

### `config.py` — 全局配置
集中管理所有可调参数，包括模型名称、目录路径、记忆窗口大小、RAG 分块参数等。
支持通过环境变量覆盖模型相关配置。

### `core.py` — 对话引擎
`MultimodalAgent` 类是整个系统的入口，负责：
- 组装 system prompt + 历史上下文 + 当前消息
- 驱动 Ollama 进行多模态推理（文本 + 图像）
- 实现 ReAct 风格的工具调用循环
- 提供同步 (`chat`) 和流式 (`chat_stream`) 两种接口

### `memory.py` — 记忆系统
两层记忆架构：
- **短期记忆**：对话历史列表（固定窗口 FIFO）
- **长期记忆**：基于向量嵌入的语义检索
  - `VectorStore`：轻量级内存向量存储
  - `EmbeddingService`：通过 Ollama 生成嵌入向量
  - `MemoryManager`：统一管理接口，支持关键词回退检索

### `rag.py` — RAG 文档检索
文档索引与检索引擎：
- 滑动窗口分块（可配置块大小和重叠）
- 向量化后存入 VectorStore
- 支持 txt/md/py/json/csv/html/pdf 格式
- 索引数据持久化到 `data/knowledge_base/index.json`

### `search.py` — Web 搜索
基于 DuckDuckGo HTML 接口（无需 API Key）的搜索引擎：
- 搜索结果解析（标题 + 摘要 + URL）
- 网页文本提取（移除干扰元素）
- SSRF 防护（拒绝访问内网/回环地址）

### `tools.py` — 工具定义与执行器
- `TOOLS`：OpenAI 兼容的函数调用 JSON Schema 列表
- `ToolExecutor`：工具路由器，根据 tool name 分派到对应后端

## 数据流

```
用户消息 → MultimodalAgent.chat()
  → MemoryManager.add_message()    # 记录到历史
  → _build_messages()              # 组装 LLM 输入
  → ollama.chat(tools=TOOLS)       # 调用模型
  → [如有 tool_calls]
     → ToolExecutor.execute()      # 执行工具
     → 结果追加到 messages
     → 重新调用模型
  → 最终文本回复
  → MemoryManager.add_message()    # 记录回复
  → 自动保存图像描述到长期记忆
```

# 🧠 多模态理解智能体

<p align="center">
  <strong>Multimodal Understanding Agent</strong><br/>
  基于 Qwen3-VL:30B + Ollama 的本地多模态 AI 智能体
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/LLM-Qwen3--VL:30B-orange" alt="Model"/>
  <img src="https://img.shields.io/badge/Backend-Ollama-green" alt="Ollama"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License"/>
</p>

---

> 支持**文本对话、图像理解、跨模态推理、长期记忆、RAG 文档检索**和**自动联网搜索**，
> 提供 CLI 与 Web UI 双端交互方式，所有推理完全在本地完成。

---

## ✨ 核心特性

| 特性 | 描述 |
|------|------|
| 🖼️ **多模态理解** | 接收图像 + 文本输入，深度分析图像内容并进行跨模态推理 |
| 🧠 **长期记忆** | 基于向量嵌入的语义记忆系统，跨对话持久化知识和图像分析结果 |
| 📚 **RAG 文档检索** | 上传文档自动分块向量化，实现精准语义检索增强生成 |
| 🔍 **自动联网搜索** | 信息不足时自动调用 DuckDuckGo 搜索获取最新资讯 |
| 🛠️ **工具调用循环** | ReAct 风格的多轮工具调用，模型自主决策何时使用何种工具 |
| 🌐 **双端界面** | 提供命令行 (CLI) 和 Web UI 两种交互方式 |
| 🔒 **安全防护** | SSRF 防护、文件类型白名单、请求超时控制 |

---

## 📁 项目结构

```
Multimodal_Understanding/
├── main.py              # CLI 命令行入口
├── web_app.py           # Web 界面入口 (Flask)
├── requirements.txt     # Python 依赖
├── README.md            # 项目文档（本文件）
├── agent/               # 智能体核心包
│   ├── __init__.py      #   包导出
│   ├── config.py        #   全局配置（模型、路径、参数）
│   ├── core.py          #   核心引擎：对话 + 工具调用循环
│   ├── memory.py        #   记忆系统：向量存储 + 语义检索
│   ├── rag.py           #   RAG 系统：文档索引 + 分块检索
│   ├── search.py        #   Web 搜索：DuckDuckGo + SSRF 防护
│   └── tools.py         #   工具定义与执行器
├── data/
│   ├── knowledge_base/  # RAG 索引持久化
│   ├── memory/          # 记忆 JSON 持久化
│   └── uploads/         # 用户上传文件
└── static/
    └── index.html       # Web UI 前端（单文件 SPA）
```

---

## 🚀 快速开始

### 1. 前置条件

- **Python 3.10+**
- **Ollama** 已安装并运行 → [安装指南](https://ollama.com/download)

### 2. 拉取模型

```bash
# 聊天 / 视觉模型
ollama pull qwen3-vl:30b

# 嵌入向量模型（用于记忆和 RAG 检索）
ollama pull qwen2.5:7b-instruct
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 启动

<table>
<tr><th>CLI 模式</th><th>Web 模式</th></tr>
<tr>
<td>

```bash
python main.py
```

</td>
<td>

```bash
python web_app.py --port 8080
# 浏览器打开 http://localhost:8080
```

</td>
</tr>
</table>

---

## 💻 CLI 命令参考

| 命令 | 说明 |
|------|------|
| `/image <路径>` | 附加图像到下一条消息 |
| `/doc <路径>` | 索引文档到知识库 |
| `/memory` | 显示记忆统计信息 |
| `/think` | 切换模型内部推理显示 |
| `/clear` | 清除对话历史（保留长期记忆） |
| `/save` | 强制保存记忆到磁盘 |
| `/help` | 显示帮助信息 |
| `/quit` | 退出程序 |

> **💡 内联图像**：在消息中使用 `[img:path/to/photo.jpg]` 直接引用图像，无需先执行 `/image`。

---

## 🌐 Web API 参考

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/chat` | `POST` | 同步对话（支持 `multipart/form-data` 图像上传） |
| `/api/chat/stream` | `POST` | SSE 流式对话（逐 token 推送） |
| `/api/upload_doc` | `POST` | 上传并索引文档到 RAG 知识库 |
| `/api/memory` | `GET` | 获取记忆系统统计信息 |
| `/api/history` | `GET` | 获取最近 50 条对话历史 |
| `/api/clear` | `POST` | 清空对话历史（长期记忆保留） |
| `/api/save` | `POST` | 强制持久化记忆到磁盘 |

---

## ⚙️ 环境变量配置

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MM_MODEL` | `qwen3-vl:30b` | 聊天 / 视觉模型名称 |
| `MM_EMBED_MODEL` | `qwen2.5:7b-instruct` | 嵌入向量模型名称 |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama 服务地址 |

更多可调参数见 [`agent/config.py`](agent/config.py)（记忆窗口、RAG 分块大小、搜索结果数等）。

---

## 🏗️ 架构概览

```
用户输入 (文本 + 图像)
        │
        ▼
┌──────────────────────┐
│   MultimodalAgent    │  ← core.py
│   (对话引擎)          │
├──────────────────────┤
│  1. 记录到记忆        │
│  2. 构建 messages     │
│  3. 调用 LLM         │
│  4. 工具调用循环  ─────┼──────┐
│  5. 返回最终回复       │      │
└──────────────────────┘      │
         │                     ▼
         │              ┌──────────────┐
         │              │ ToolExecutor │  ← tools.py
         │              ├──────────────┤
         │              │ web_search   │──→ DuckDuckGo
         │              │ recall_memory│──→ MemoryManager
         │              │ save_memory  │──→ MemoryManager
         │              │ search_kb    │──→ RAGSystem
         │              │ index_doc    │──→ RAGSystem
         │              │ fetch_webpage│──→ WebSearch
         │              └──────────────┘
         ▼
┌──────────────────────┐
│   MemoryManager      │  ← memory.py
├──────────────────────┤
│  短期: 对话历史       │
│  长期: VectorStore    │
│     ├─ 知识存储       │
│     └─ 图像存储       │
└──────────────────────┘
```

### ReAct 工具调用循环

```
while 轮次 < max_tool_rounds:
    response = LLM(messages + tools_schema)
    if response 包含 tool_calls:
        逐个执行工具 → 结果以 tool 角色追加到 messages
        continue  ← 携带工具结果重新请求 LLM
    else:
        提取最终文本回复 → 过滤 <think> 块 → 返回给用户
        break
```

---

## 📝 开发说明

### 添加新工具

1. 在 [`agent/tools.py`](agent/tools.py) 的 `TOOLS` 列表中添加 JSON Schema 定义
2. 在 `ToolExecutor` 类中添加处理方法 `_your_tool(self, ...)`
3. 在 `execute()` 的 `dispatch` 字典中注册 `"your_tool": self._your_tool`

### 数据持久化

| 数据 | 存储位置 | 说明 |
|------|----------|------|
| 对话记忆 | `data/memory/memory.json` | 对话历史 + 知识向量 + 图像记忆 |
| RAG 索引 | `data/knowledge_base/index.json` | 文档分块 + 向量索引 |
| 上传文件 | `data/uploads/` | UUID 重命名，防止冲突 |

> 每 5 条消息自动保存，也可随时通过 CLI `/save` 或 API `POST /api/save` 手动触发。

---

## 👤 作者

**Jiangsheng Yu** — 作者 & 维护者

---

## 📄 License

本项目采用 [MIT License](https://opensource.org/licenses/MIT) 开源。

Copyright (c) 2026 Jiangsheng Yu

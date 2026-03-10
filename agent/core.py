"""
核心智能体引擎 — 多模态对话 + 自动工具调用循环

本模块实现了 :class:`MultimodalAgent`，它：

1. 通过 Ollama SDK 驱动 qwen3-vl:30b 模型进行多模态（文本+图像）推理
2. 实现了 *ReAct-style* 工具调用循环：模型可自主决定调用工具
   （Web 搜索、记忆存取、知识库检索）并将工具结果反馈给模型继续推理
3. 提供同步 :meth:`chat` 和流式 :meth:`chat_stream` 两种对话接口
4. 自动管理对话历史、图像描述的持久化记忆
"""

import os
import re
from typing import List, Dict, Optional, Any, Generator

import ollama as _ollama

from .config import MODEL_NAME, MAX_CONTEXT_MESSAGES
from .memory import MemoryManager
from .rag import RAGSystem
from .search import WebSearch
from .tools import TOOLS, ToolExecutor

SYSTEM_PROMPT = """\
You are a powerful multimodal AI assistant with cross-modal reasoning abilities.

**Capabilities**
1. Multimodal understanding – you can perceive and analyse images, documents, and text.
2. Cross-modal reasoning – you connect information across text, images, and prior context to draw conclusions.
3. Persistent memory – you store and recall important facts, image analyses, and past conversations. \
Use `recall_memory` when the user references something discussed before.
4. Knowledge retrieval – you can search indexed documents via `search_knowledge_base`.
5. Web search – when your knowledge is insufficient or the user needs up-to-date information, use `web_search`.

**Guidelines**
- Provide detailed, accurate image analyses when images are shown.
- Proactively use `web_search` when you are uncertain or the question involves recent events / niche facts.
- Use `save_memory` to persist important conclusions, user preferences, or notable observations.
- When reasoning across modalities, explicitly describe the connections you make.
- Be thorough yet concise.
"""

# qwen3 系列模型在回复中可能包含 <think>…</think> 内部推理块，
# 默认情况下需要过滤掉它们，只展示最终回答给用户。
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class MultimodalAgent:
    """多模态理解智能体

    整合了对话推理、工具调用、长期记忆与 RAG 文档检索能力。

    Attributes:
        memory: 记忆管理器，负责对话历史与向量记忆的存取
        rag: RAG 系统，负责文档索引与语义检索
        web_search: Web 搜索引擎（DuckDuckGo）
        tool_executor: 工具路由器，将模型的工具调用分派到对应后端
        show_thinking: 是否展示模型的内部推理过程
        max_tool_rounds: 单次对话允许的最大工具调用轮数（防止无限循环）
        on_tool_call: 可选回调，在工具被调用时触发（用于 UI 状态更新）
    """

    def __init__(self):
        self.memory = MemoryManager()
        self.rag = RAGSystem()
        self.web_search = WebSearch()
        self.tool_executor = ToolExecutor(self.memory, self.rag, self.web_search)

        self.show_thinking = False
        self.max_tool_rounds = 6

        # Callback for live status updates (set by CLI)
        self.on_tool_call: Optional[Any] = None  # (name, args) -> None

    # ━━ 同步对话入口 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def chat(self, user_input: str,
             images: Optional[List[str]] = None) -> str:
        """发送消息（可附带图像路径列表）并获取完整回复。

        内部执行流程：
        1. 将用户消息记入对话历史
        2. 构建完整的 messages 列表（系统提示 + 历史 + 当前消息）
        3. 进入工具调用循环：若模型返回 tool_calls，执行工具并将结果
           追加到 messages 后重新请求模型；否则提取最终文本回复
        4. 自动存储图像描述到长期记忆

        Args:
            user_input: 用户输入的文本消息
            images: 可选的图像文件路径列表

        Returns:
            模型的最终文本回复
        """

        # 步骤 1: 将用户消息存入对话历史
        self.memory.add_message("user", user_input, images)

        # 步骤 2: 组装完整的 messages 列表供 LLM 使用
        messages = self._build_messages(user_input, images)

        # 步骤 3: 工具调用循环（最多 max_tool_rounds 轮）
        for _ in range(self.max_tool_rounds):
            response = _ollama.chat(
                model=MODEL_NAME,
                messages=messages,
                tools=TOOLS,
            )
            msg = response if not hasattr(response, "message") else response.message

            # 检查模型是否请求了工具调用
            tool_calls = None
            if hasattr(msg, "tool_calls"):
                tool_calls = msg.tool_calls
            elif isinstance(msg, dict):
                tool_calls = msg.get("tool_calls")

            if tool_calls:
                # 把模型的工具请求消息加入对话列表（保持上下文完整）
                messages.append(self._msg_to_dict(msg))

                # 逐个执行工具并将结果以 tool 角色追加到 messages
                for tc in tool_calls:
                    func_name, func_args = self._parse_tool_call(tc)
                    if self.on_tool_call:
                        self.on_tool_call(func_name, func_args)
                    result = self.tool_executor.execute(func_name, func_args)
                    messages.append({"role": "tool", "content": result})
                continue  # 携带工具结果重新请求模型

            # 无工具调用 → 提取最终文本回复
            content = self._extract_content(msg)
            display = self._process_thinking(content)

            self.memory.add_message("assistant", display)

            # 每 5 条消息自动持久化记忆（避免崩溃丢失）
            if len(self.memory.conversation_history) % 5 == 0:
                self.memory.save()

            # 自动将图像分析结果存入长期记忆，以便后续跨会话回忆
            if images:
                for img_path in images:
                    if not self.memory.get_image_description(img_path):
                        desc = (
                            f"User asked: {user_input[:200]} | "
                            f"Response: {display[:300]}"
                        )
                        self.memory.add_image_memory(img_path, desc)

            return display

        return "Reached the maximum tool-calling rounds. Please try rephrasing."

    # ━━ 流式对话入口 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def chat_stream(self, user_input: str,
                    images: Optional[List[str]] = None) -> Generator[Dict[str, Any], None, None]:
        """流式返回对话结果，适用于 SSE / WebSocket 场景。

        生成器依次 yield 以下类型的事件字典：

        - ``{"type": "tool",  "name": ..., "args": ...}``  — 工具被调用
        - ``{"type": "token", "content": ...}``            — 增量文本 token
        - ``{"type": "done",  "full_response": ...}``      — 完整回复（结束标记）

        工具调用阶段采用非流式请求（需要完整解析 tool_calls），
        最终回复阶段切换为逐 token 流式输出。
        """
        self.memory.add_message("user", user_input, images)
        messages = self._build_messages(user_input, images)

        for _ in range(self.max_tool_rounds):
            # 先用非流式调用检测是否有 tool_calls（流式模式下无法可靠解析工具请求）
            response = _ollama.chat(
                model=MODEL_NAME,
                messages=messages,
                tools=TOOLS,
            )
            msg = response if not hasattr(response, "message") else response.message

            tool_calls = None
            if hasattr(msg, "tool_calls"):
                tool_calls = msg.tool_calls
            elif isinstance(msg, dict):
                tool_calls = msg.get("tool_calls")

            if tool_calls:
                messages.append(self._msg_to_dict(msg))
                for tc in tool_calls:
                    func_name, func_args = self._parse_tool_call(tc)
                    if self.on_tool_call:
                        self.on_tool_call(func_name, func_args)
                    yield {"type": "tool", "name": func_name, "args": func_args}
                    result = self.tool_executor.execute(func_name, func_args)
                    messages.append({"role": "tool", "content": result})
                continue

            # 无工具调用 → 以流式方式重新请求模型并逐 token 输出最终回复
            # 注：虽然上面的非流式调用已有完整回复，但这里重新请求以获得
            # token-by-token 的流式体验（对 Web UI 的 SSE 至关重要）。
            full_content = ""
            in_think = False
            for chunk in _ollama.chat(
                model=MODEL_NAME,
                messages=messages,
                stream=True,
            ):
                token = ""
                if hasattr(chunk, "message"):
                    token = getattr(chunk.message, "content", "") or ""
                elif isinstance(chunk, dict):
                    token = chunk.get("message", {}).get("content", "")
                if not token:
                    continue
                full_content += token

                # 流式过滤 <think>…</think> 内部推理块
                if not self.show_thinking:
                    if "<think>" in token:
                        in_think = True
                    if in_think:
                        if "</think>" in token:
                            in_think = False
                        continue
                yield {"type": "token", "content": token}

            display = self._process_thinking(full_content)
            self.memory.add_message("assistant", display)

            if len(self.memory.conversation_history) % 5 == 0:
                self.memory.save()

            if images:
                for img_path in images:
                    if not self.memory.get_image_description(img_path):
                        desc = (
                            f"User asked: {user_input[:200]} | "
                            f"Response: {display[:300]}"
                        )
                        self.memory.add_image_memory(img_path, desc)

            yield {"type": "done", "full_response": display}
            return

        yield {"type": "done", "full_response": "Reached the maximum tool-calling rounds."}

    # ━━ 消息构建 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _build_messages(self, user_input: str,
                        images: Optional[List[str]] = None) -> List[Dict]:
        """构建完整的 messages 列表，包括系统提示、历史上下文和当前用户消息。

        历史消息中的图像仅以文件名标注（不重新发送字节），当前消息的图像
        通过 Ollama 的 ``images`` 字段以文件路径形式传递。
        """
        messages: List[Dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

        # 取最近 N 条历史消息（排除刚加入的当前用户消息，后面单独添加）
        history = self.memory.get_recent_history(MAX_CONTEXT_MESSAGES)
        for msg in history[:-1]:
            api_msg: Dict[str, Any] = {
                "role": msg["role"],
                "content": msg["content"],
            }
            # 历史图像仅以文件名形式标注，节省上下文 token 开销
            if msg.get("images"):
                names = ", ".join(os.path.basename(p) for p in msg["images"])
                api_msg["content"] = f"[Attached images: {names}]\n{api_msg['content']}"
            messages.append(api_msg)

        # Current turn
        current: Dict[str, Any] = {"role": "user", "content": user_input}
        if images:
            current["images"] = images
        messages.append(current)

        return messages

    # ━━ 响应后处理 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _process_thinking(self, content: str) -> str:
        """根据 show_thinking 开关决定是否移除 <think> 块。"""
        if self.show_thinking:
            return content
        clean = _THINK_RE.sub("", content).strip()
        return clean if clean else content

    @staticmethod
    def _extract_content(msg: Any) -> str:
        """统一提取 ollama 响应对象或字典中的文本内容。"""
        if hasattr(msg, "content"):
            return msg.content or ""
        if isinstance(msg, dict):
            return msg.get("content", "")
        return str(msg)

    @staticmethod
    def _msg_to_dict(msg: Any) -> Dict:
        """将 ollama Message 对象转换为普通字典（用于 messages 列表）。"""
        if isinstance(msg, dict):
            return msg
        d: Dict[str, Any] = {
            "role": getattr(msg, "role", "assistant"),
            "content": getattr(msg, "content", "") or "",
        }
        tc = getattr(msg, "tool_calls", None)
        if tc:
            d["tool_calls"] = [
                {
                    "function": {
                        "name": (
                            c.function.name
                            if hasattr(c, "function")
                            else c.get("function", {}).get("name", "")
                        ),
                        "arguments": (
                            c.function.arguments
                            if hasattr(c, "function")
                            else c.get("function", {}).get("arguments", {})
                        ),
                    }
                }
                for c in tc
            ]
        return d

    @staticmethod
    def _parse_tool_call(tc: Any):
        """解析工具调用对象，返回 (函数名, 参数字典)。"""
        if hasattr(tc, "function"):
            return tc.function.name, tc.function.arguments
        if isinstance(tc, dict):
            f = tc.get("function", {})
            return f.get("name", ""), f.get("arguments", {})
        return "", {}

    # ━━ 便捷方法 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def index_document(self, file_path: str) -> str:
        """将文档文件索引到 RAG 知识库。"""
        return self.rag.index_document(file_path)

    def get_memory_stats(self) -> Dict[str, int]:
        """返回记忆系统的统计信息（对话数、知识条目数等）。"""
        return self.memory.get_stats()

    def clear_history(self):
        """清除对话历史（长期记忆保留）。"""
        self.memory.conversation_history = []
        self.memory.save()

    def save(self):
        """强制将所有记忆持久化到磁盘。"""
        self.memory.save()

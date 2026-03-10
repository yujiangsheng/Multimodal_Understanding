#!/usr/bin/env python3
"""
多模态理解智能体 — Web 界面

Flask 后端提供 REST API 和 SSE 流式接口，
配合 ``static/index.html`` 前端实现完整的 Web Chat UI。

API 端点：
    POST /api/chat         — 同步对话（含图像上传）
    POST /api/chat/stream   — SSE 流式对话
    POST /api/upload_doc    — 上传并索引文档
    GET  /api/memory        — 查看记忆统计
    GET  /api/history       — 获取对话历史
    POST /api/clear         — 清空对话历史
    POST /api/save          — 强制保存记忆

用法::

    python web_app.py --port 8080
"""

import os
import uuid
import time
import json
import base64
import threading
from typing import Optional

from flask import Flask, request, jsonify, send_from_directory, send_file, Response

from agent import MultimodalAgent

# ━━ 应用初始化 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")  # 用户上传文件存储目录
STATIC_DIR = os.path.join(BASE_DIR, "static")            # 前端静态文件目录
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

app = Flask(__name__, static_folder=STATIC_DIR)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 最大上传体积 50 MB

# 允许的文件类型（白名单机制，防止上传任意文件）
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "webp", "tiff"}
ALLOWED_DOC_EXTENSIONS = {"txt", "md", "pdf", "py", "json", "csv", "html"}

# 智能体实例和线程锁（Flask 多线程环境下保护对 agent 的并发访问）
agent = MultimodalAgent()
agent_lock = threading.Lock()

# 每次请求的工具调用日志
_tool_log: list = []


def _tool_callback(name: str, args: dict):
    _tool_log.append({"tool": name, "args": args, "time": time.time()})


agent.on_tool_call = _tool_callback


def _allowed_image(filename: str) -> bool:
    """检查文件名是否为允许的图像格式。"""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _allowed_doc(filename: str) -> bool:
    """检查文件名是否为允许的文档格式。"""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_DOC_EXTENSIONS


# ━━ 路由定义 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━──

@app.route("/")
def index():
    return send_file(os.path.join(STATIC_DIR, "index.html"))


@app.route("/static/<path:path>")
def static_files(path):
    return send_from_directory(STATIC_DIR, path)


@app.route("/api/chat", methods=["POST"])
def chat():
    """同步对话接口：接收文本消息 + 可选图像，返回完整回复。"""
    global _tool_log

    message = request.form.get("message", "").strip()
    if not message:
        return jsonify({"error": "Message is required"}), 400

    # 处理用户上传的图像（UUID 重命名防止文件名冲突）
    image_paths = []
    files = request.files.getlist("images")
    for f in files:
        if f and f.filename and _allowed_image(f.filename):
            ext = f.filename.rsplit(".", 1)[1].lower()
            safe_name = f"{uuid.uuid4().hex}.{ext}"
            save_path = os.path.join(UPLOAD_DIR, safe_name)
            f.save(save_path)
            image_paths.append(save_path)

    _tool_log = []  # 重置工具日志

    with agent_lock:
        try:
            response = agent.chat(message, image_paths if image_paths else None)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # 为响应构建图像缩略图（base64）
    image_data = []
    for p in image_paths:
        try:
            with open(p, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            ext = p.rsplit(".", 1)[1].lower()
            mime = f"image/{'jpeg' if ext in ('jpg', 'jpeg') else ext}"
            image_data.append({"data": b64, "mime": mime, "name": os.path.basename(p)})
        except Exception:
            pass

    return jsonify({
        "response": response,
        "tools_used": _tool_log,
        "images": image_data,
    })


@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    """流式对话接口：通过 SSE (Server-Sent Events) 逐 token 推送回复。"""
    global _tool_log

    message = request.form.get("message", "").strip()
    if not message:
        return jsonify({"error": "Message is required"}), 400

    # Handle uploaded images
    image_paths = []
    files = request.files.getlist("images")
    for f in files:
        if f and f.filename and _allowed_image(f.filename):
            ext = f.filename.rsplit(".", 1)[1].lower()
            safe_name = f"{uuid.uuid4().hex}.{ext}"
            save_path = os.path.join(UPLOAD_DIR, safe_name)
            f.save(save_path)
            image_paths.append(save_path)

    # Build base64 image data upfront (before streaming)
    image_data = []
    for p in image_paths:
        try:
            with open(p, "rb") as fh:
                b64 = base64.b64encode(fh.read()).decode()
            ext = p.rsplit(".", 1)[1].lower()
            mime = f"image/{'jpeg' if ext in ('jpg', 'jpeg') else ext}"
            image_data.append({"data": b64, "mime": mime, "name": os.path.basename(p)})
        except Exception:
            pass

    _tool_log = []

    def generate():
        # Send image info first if any
        if image_data:
            yield f"data: {json.dumps({'type': 'images', 'images': image_data})}\n\n"

        with agent_lock:
            for event in agent.chat_stream(
                message, image_paths if image_paths else None
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/upload_doc", methods=["POST"])
def upload_doc():
    """上传并索引文档到 RAG 知识库。"""
    f = request.files.get("document")
    if not f or not f.filename:
        return jsonify({"error": "No document provided"}), 400
    if not _allowed_doc(f.filename):
        return jsonify({"error": f"Unsupported file type. Allowed: {ALLOWED_DOC_EXTENSIONS}"}), 400

    safe_name = f"{uuid.uuid4().hex}_{f.filename}"
    save_path = os.path.join(UPLOAD_DIR, safe_name)
    f.save(save_path)

    with agent_lock:
        result = agent.index_document(save_path)

    return jsonify({"result": result, "filename": f.filename})


@app.route("/api/memory", methods=["GET"])
def memory_stats():
    """返回记忆系统统计信息。"""
    return jsonify(agent.get_memory_stats())


@app.route("/api/history", methods=["GET"])
def history():
    """返回最近 50 条对话历史（不含图像字节，仅含标记）。"""
    msgs = agent.memory.get_recent_history(50)
    clean = []
    for m in msgs:
        entry = {"role": m["role"], "content": m["content"]}
        if m.get("images"):
            entry["has_images"] = True
            entry["image_count"] = len(m["images"])
        clean.append(entry)
    return jsonify(clean)


@app.route("/api/clear", methods=["POST"])
def clear():
    """清空对话历史（长期记忆保留）。"""
    with agent_lock:
        agent.clear_history()
    return jsonify({"status": "ok"})


@app.route("/api/save", methods=["POST"])
def save():
    """强制将记忆持久化到磁盘。"""
    with agent_lock:
        agent.save()
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    print(f"\n  🌐  Multimodal Agent Web UI")
    print(f"  →  http://localhost:{args.port}\n")
    app.run(host="0.0.0.0", port=args.port, debug=False)

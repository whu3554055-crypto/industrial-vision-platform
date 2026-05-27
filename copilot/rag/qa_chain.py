"""Question answering over FAISS index."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivp.config_loader import load_yaml


def answer_question(question: str, index, chunks, config_path: Path) -> str:
    cfg = load_yaml(config_path)
    top_k = cfg["retrieval"]["top_k"]
    docs = index.similarity_search(question, k=top_k)
    context = "\n---\n".join(d.page_content for d in docs)

    provider = cfg["llm"].get("provider", "template")
    if provider == "template":
        return (
            f"【问题】{question}\n\n"
            f"【检索上下文】\n{context}\n\n"
            f"【说明】Lite 模式：以上为 Top-{top_k} 检索结果。"
            f"配置 llm.provider=dashscope 可启用生成式回答。"
        )

    if provider == "dashscope":
        return _dashscope_answer(question, context, cfg)

    return context


def _dashscope_answer(question: str, context: str, cfg: dict) -> str:
    import os

    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        return "DASHSCOPE_API_KEY not set in .env"

    from langchain_community.chat_models import ChatTongyi
    from langchain_core.messages import HumanMessage

    llm = ChatTongyi(model=cfg["llm"].get("model", "qwen-plus"), dashscope_api_key=api_key)
    prompt = f"基于以下规范片段回答问题，不知道就说不知道。\n\n{context}\n\n问题：{question}"
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return str(getattr(response, "content", response))
    except Exception as e:
        return (
            f"【DashScope 调用失败】{e}\n\n"
            f"请检查：1) DASHSCOPE_API_KEY 是否有效且已开通模型；"
            f"2) 账户余额/权限；3) 模型名 {cfg['llm'].get('model')} 是否可用。\n\n"
            f"【检索上下文（Lite 回退）】\n{context}"
        )

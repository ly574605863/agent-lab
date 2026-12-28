"""阶段 B · 零框架 ReAct Agent

不依赖任何 Agent 框架，只用「模型调用 + 工具 + while 循环」实现一个最小 Agent。

核心思想（见《Agent 框架教程：从 API 调用到 Harness》）：
    Agent = 模型（策略）+ 循环（控制流）+ 工具（动作空间）+ 上下文（状态）

设计要点：
1. 模型调用抽象成 LLM 协议 —— 可以接真实 OpenAI 兼容 API，也可以用内置 mock 跑通（无需 key）。
2. 循环的三个上限：max_steps（防死循环）、token 预算（防上下文腐化）、超时（外层控制）。
3. 工具报错是「观察」而不是「崩溃」——把错误信息回喂给模型。

运行（用 mock 模型，无需 API Key）：
    python stage_b_react.py --mock

运行（接 DeepSeek / 任意 OpenAI 兼容 API）：
    1) 复制 .env.example 为 .env，填入 API Key（.env 已在 .gitignore 里，不会提交）
    2) python stage_b_react.py --task "北京今天天气怎么样" --model deepseek-v4.1-flash-1214

    也可以用环境变量：
    export DEEPSEEK_API_KEY=...            # 或 OPENAI_API_KEY
    export DEEPSEEK_BASE_URL=https://...   # 可选，默认阿里云百炼地址
    export DEEPSEEK_MODEL=deepseek-v4.1-flash-1214

运行单元测试：
    python -m pytest stage-b/ -q   （或 python stage-b/test_react.py）
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from typing import Any, Protocol


# ---------------------------------------------------------------------------
# 极简 .env 加载：不依赖 python-dotenv，读到赋值就写进 os.environ
# ---------------------------------------------------------------------------

def load_dotenv(path: str | None = None) -> None:
    """从项目根目录的 .env 读取 KEY=VALUE；已存在的环境变量优先，不覆盖。"""
    if path is None:
        # stage-b/stage_b_react.py -> agent-lab/.env
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(os.path.dirname(here), ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


load_dotenv()



# ---------------------------------------------------------------------------
# 消息与工具结果的数据结构
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ToolCall:
    """模型请求的一次工具调用。"""
    id: str
    name: str
    args: dict[str, Any]


@dataclasses.dataclass
class ModelResponse:
    """模型的一轮输出：要么收尾给出文字，要么请求调用工具。"""
    content: str
    tool_calls: list[ToolCall]


class Tool(Protocol):
    """一个工具：有名字、有描述（给模型看）、有执行逻辑。"""
    name: str
    description: str

    def run(self, **kwargs: Any) -> str: ...


class LLM(Protocol):
    """模型抽象：给定消息历史，返回一轮输出。"""
    def respond(self, messages: list[dict[str, Any]], tools: list[Tool]) -> ModelResponse: ...


# ---------------------------------------------------------------------------
# 示例工具
# ---------------------------------------------------------------------------

class CalculatorTool:
    name = "calculator"
    description = "计算一个数学表达式，例如 3 + 4 * 2"

    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "要计算的数学表达式，只含数字和 + - * / ( ) . %"},
            },
            "required": ["expression"],
        }

    def run(self, expression: str) -> str:
        # 用安全的白名单方式计算，避免 eval 任意代码
        allowed = set("0123456789+-*/().% ")
        if any(ch not in allowed for ch in expression):
            raise ValueError(f"表达式含非法字符: {expression!r}")
        return str(eval(expression, {"__builtins__": {}}, {}))


class SearchTool:
    name = "search"
    description = "在知识库里检索，返回相关片段"

    _DATA = {
        "北京": "北京今天晴，气温 3~15 摄氏度。",
        "上海": "上海今天多云，气温 8~18 摄氏度。",
        "深圳": "深圳今天小雨，气温 16~24 摄氏度。",
    }

    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词，例如「北京」或「天气」"},
            },
            "required": ["query"],
        }

    def run(self, query: str) -> str:
        for key, text in self._DATA.items():
            if key in query:
                return text
        return "（未找到相关结果）"


# ---------------------------------------------------------------------------
# Mock 模型：用规则模拟「决策 + 工具调用」，用于无 key 验证循环逻辑
# ---------------------------------------------------------------------------

class MockLLM:
    """一个确定性的假模型：看到「计算/天气」就调用对应工具，否则直接收尾。

    它演示的是 Agent 的循环骨架，而不是真实推理质量。
    """

    def __init__(self) -> None:
        self._seen: list[str] = []

    def respond(self, messages: list[dict[str, Any]], tools: list[Tool]) -> ModelResponse:
        # 关键：先检查「本轮是否已经拿到工具结果」。
        # 若最后一轮循环已经产生了 tool 消息（且尚未收尾），就收尾，避免死循环。
        # 判断依据：messages 里 tool 消息的数量是否已经「多于」assistant 里 tool_calls 的数量。
        # 简化做法：若最后一条消息是 tool，说明工具刚执行完，立即收尾。
        if messages and messages[-1]["role"] == "tool":
            last_tool = messages[-1]["content"]
            return ModelResponse(content=f"根据结果，答案是：{last_tool}", tool_calls=[])

        # 找到最后一个用户消息里的任务文本
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

        if "天气" in last_user and any(t.name == "search" for t in tools):
            return ModelResponse(content="", tool_calls=[ToolCall(id="c1", name="search", args={"query": last_user})])

        if any(t.name == "calculator" for t in tools) and any(ch.isdigit() for ch in last_user):
            return ModelResponse(
                content="",
                tool_calls=[ToolCall(id="c2", name="calculator", args={"expression": last_user.split()[-1]})],
            )

        return ModelResponse(content="已完成（无需工具）。", tool_calls=[])


# ---------------------------------------------------------------------------
# 核心循环
# ---------------------------------------------------------------------------

def run_agent(
    llm: LLM,
    goal: str,
    tools: list[Tool],
    *,
    max_steps: int = 8,
    token_budget: int = 6000,
) -> list[dict[str, Any]]:
    """最小 ReAct 循环。返回完整轨迹，供评测与观测。

    - max_steps：步数上限，防死循环
    - token_budget：上下文预算，超限就裁剪最早的消息（第 C2 阶段展开）
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "你是一个助手。需要信息时调用工具，否则直接回答。"},
        {"role": "user", "content": goal},
    ]
    tool_by_name = {t.name: t for t in tools}

    for step in range(max_steps):
        response = llm.respond(messages, tools)
        messages.append({"role": "assistant", "content": response.content, "tool_calls": response.tool_calls})

        if not response.tool_calls:
            break  # 无工具调用 = 收尾

        for call in response.tool_calls:
            tool = tool_by_name.get(call.name)
            try:
                output = tool.run(**call.args) if tool else f"未知工具: {call.name}"
            except Exception as error:  # 工具报错是观察，不是崩溃
                output = f"ERROR: {type(error).__name__}: {error}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(output)[:2000]})

        messages = _fit_budget(messages, token_budget)

    return messages


def _fit_budget(messages: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    """粗略的 token 预算裁剪：按字符数估算，超限时丢弃最早的非 system 消息。"""
    def est(m: dict[str, Any]) -> int:
        return len(str(m.get("content", ""))) // 4 + len(str(m.get("tool_calls", ""))) // 8

    total = sum(est(m) for m in messages)
    # 始终保留 system + 最后一条，从前面开始丢
    idx = 1
    while total > budget and idx < len(messages) - 1:
        if messages[idx]["role"] != "system":
            total -= est(messages[idx])
            messages.pop(idx)
        else:
            idx += 1
    return messages


def render_trajectory(messages: list[dict[str, Any]]) -> str:
    """把轨迹渲染成可读文本，方便观测每一步的「思考/行动/观察」。"""
    lines = []
    for m in messages:
        role = m["role"]
        if role == "tool":
            lines.append(f"  [观察] {m['content']}")
        elif role == "assistant":
            calls = m.get("tool_calls") or []
            if calls:
                for c in calls:
                    lines.append(f"  [行动] 调用 {c.name}({c.args})")
            if m.get("content"):
                lines.append(f"  [回答] {m['content']}")
        elif role == "user":
            lines.append(f"[任务] {m['content']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="北京今天天气怎么样")
    parser.add_argument("--mock", action="store_true", help="用内置 mock 模型，无需 API Key")
    parser.add_argument("--model", default=None, help="覆盖模型名，例如 deepseek-v4.1-flash-1214")
    args = parser.parse_args()

    if args.model:
        os.environ["DEEPSEEK_MODEL"] = args.model

    tools: list[Tool] = [SearchTool(), CalculatorTool()]
    llm: LLM = MockLLM() if args.mock else _make_openai_llm()

    if not args.mock and llm is None:
        print("未配置 API Key（可用 DEEPSEEK_API_KEY / OPENAI_API_KEY 环境变量，或写进 agent-lab/.env）。")
        print("也可以加 --mock 离线验证循环逻辑。")
        return

    print(f"模型：{llm}")
    trajectory = run_agent(llm, args.task, tools)
    print(render_trajectory(trajectory))
    print("\n--- 完整消息数：", len(trajectory))


# 默认接阿里云百炼（DashScope）OpenAI 兼容模式，可换任意兼容端点
DEFAULT_BASE_URL = "https://ws-sc9rabnh0vdtfr1g.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash-1214"


def _serialize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把内部消息格式转成 OpenAI 兼容格式。

    关键：内部存的是 dataclass 形态（assistant 带 ToolCall / tool 带 tool_call_id），
    直接丢给真实 API 会报错 —— 必须还原成 OpenAI 认识的四段式：
        user -> assistant(tool_calls) -> tool(tool_call_id) -> assistant

    这是「mock 能跑、真 API 报错」最容易踩的一脚。
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role in ("system", "user"):
            out.append({"role": role, "content": str(m.get("content", ""))})
        elif role == "assistant":
            calls = m.get("tool_calls") or []
            if calls:
                out.append({
                    "role": "assistant",
                    "content": str(m.get("content", "") or ""),
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": _json(c.args)},
                        }
                        for c in calls
                    ],
                })
            else:
                out.append({"role": "assistant", "content": str(m.get("content", ""))})
        elif role == "tool":
            out.append({
                "role": "tool",
                "tool_call_id": m.get("tool_call_id", ""),
                "content": str(m.get("content", "")),
            })
    return out


def _json(obj: Any) -> str:
    import json
    try:
        return json.dumps(obj, ensure_ascii=False)
    except TypeError:
        return "{}"


def _make_openai_llm() -> LLM | None:
    """接真实 OpenAI 兼容 API。返回 None 表示未配置或依赖缺失。"""
    try:
        from openai import OpenAI
    except ImportError:
        return None
    key = (
        os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
    )
    if not key:
        return None
    base = (
        os.environ.get("DEEPSEEK_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or DEFAULT_BASE_URL
    )
    model = (
        os.environ.get("DEEPSEEK_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or DEFAULT_MODEL
    )
    client = OpenAI(api_key=key, base_url=base, timeout=60)

    class OpenAILLM:
        def respond(self, messages: list[dict[str, Any]], tools: list[Tool]) -> ModelResponse:
            tool_schemas = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters() if hasattr(t, "parameters") else {"type": "object", "properties": {}, "required": []},
                    },
                }
                for t in tools
            ]
            resp = client.chat.completions.create(
                model=model,
                messages=_serialize_messages(messages),
                tools=tool_schemas or None,
                temperature=0,
            )
            choice = resp.choices[0].message
            calls = [
                ToolCall(id=tc.id, name=tc.function.name, args=_safe_json(tc.function.arguments))
                for tc in (choice.tool_calls or [])
            ]
            return ModelResponse(content=choice.content or "", tool_calls=calls)

        def __repr__(self) -> str:
            return f"OpenAICompatibleLLM(model={model!r}, base_url={base!r})"

    return OpenAILLM()


def _safe_json(text: str) -> dict[str, Any]:
    import json
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


if __name__ == "__main__":
    main()

"""阶段 B 单元测试：验证 ReAct 循环的核心不变量。

运行：python -m pytest stage-b/test_react.py -q
（或 python stage-b/test_react.py）
"""

from __future__ import annotations

from stage_b_react import (
    CalculatorTool,
    MockLLM,
    SearchTool,
    _fit_budget,
    run_agent,
)


def test_weather_task_terminates_and_uses_search():
    """天气任务应调用 search 工具，且能在 max_steps 内收尾（不无限循环）。"""
    traj = run_agent(MockLLM(), "北京今天天气怎么样", [SearchTool(), CalculatorTool()])
    tool_names = [c.name for m in traj if m["role"] == "assistant" for c in m.get("tool_calls", [])]
    assert "search" in tool_names
    # 收尾：最后一条 assistant 消息没有 tool_calls
    last = traj[-1]
    assert last["role"] == "assistant"
    assert not last.get("tool_calls")
    # 不应跑满 max_steps（说明及时收尾，而非耗尽步数）
    assert len(traj) < 8


def test_calculator_task_terminates():
    traj = run_agent(MockLLM(), "帮我算一下 3+4*2", [CalculatorTool()])
    tool_names = [c.name for m in traj if m["role"] == "assistant" for c in m.get("tool_calls", [])]
    assert "calculator" in tool_names
    assert traj[-1]["role"] == "assistant" and not traj[-1].get("tool_calls")


def test_no_tool_task_answers_directly():
    traj = run_agent(MockLLM(), "你好", [SearchTool(), CalculatorTool()])
    tool_names = [c.name for m in traj if m["role"] == "assistant" for c in m.get("tool_calls", [])]
    assert tool_names == []  # 不该调用任何工具
    assert traj[-1]["role"] == "assistant"


def test_calculator_result_is_correct():
    """工具本身的计算应正确（3+4*2 = 11，验证的是工具而非 Agent 循环）。"""
    assert CalculatorTool().run(expression="3+4*2") == "11"


def test_fit_budget_preserves_system_and_tail():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "x" * 1000},
        {"role": "tool", "content": "tail"},
    ]
    out = _fit_budget(msgs, budget=10)
    assert out[0]["role"] == "system"
    assert out[-1]["content"] == "tail"


if __name__ == "__main__":
    import sys

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed")

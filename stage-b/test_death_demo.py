"""八种死法复现的回归测试：保证文章里引用的数字不会随代码改动漂移。

运行：python stage-b/test_death_demo.py
"""

from __future__ import annotations

from death_demo import (
    demo_1_context_rot,
    demo_2_blowup,
    demo_3_pollution,
    demo_4_crash,
    demo_5_lost,
    demo_6_danger,
    demo_7_blind,
    demo_8_rebuild,
)


def test_death1_budget_drops_original_goal():
    r = demo_1_context_rot()
    assert r["tokens"] > 4000, "20 轮后必然远超预算"
    assert r["goal_survived"] is False, "丢最早消息会把最初目标也丢掉"


def test_death2_truncation_loses_the_error_line():
    r = demo_2_blowup()
    assert r["over_budget_x"] > 100
    assert r["error_survived"] is False, "硬截断保住了预算，但把错误行也截掉了"


def test_death3_isolation_keeps_main_task_share():
    r = demo_3_pollution()
    assert r["main_share_naive"] < 0.1
    assert r["main_share_isolated"] > 0.5


def test_death4_checkpoint_resumes():
    r = demo_4_crash()
    assert r["redone_naive"] == 20
    assert r["redone_ckpt"] == 3


def test_death5_todo_is_computable():
    r = demo_5_lost()
    assert r["naive_coverage"] < 0.5
    assert r["ok_coverage"] == 1.0


def test_death6_gate_blocks_dangerous_command():
    r = demo_6_danger()
    assert r["executed_naive"] == 1
    assert r["blocked"] == 1


def test_death7_trace_points_to_failed_step():
    r = demo_7_blind()
    assert r["spans"] == 8
    assert r["failed_step"] == 5


def test_death8_bare_loop_provides_nothing():
    r = demo_8_rebuild()
    assert r["provided"] == 0
    assert r["total"] == 7


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed")

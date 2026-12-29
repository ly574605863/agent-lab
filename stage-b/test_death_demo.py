"""八种死法复现的回归测试：保证文章里引用的数字不会随代码改动漂移。

运行：python stage-b/test_death_demo.py

注意：数字来自本机真实文件（nanoGPT 语料/checkpoint、安装日志），
如果换了机器或素材变了，这些断言会第一时间告诉你「文章里的数字该改了」。
"""

from __future__ import annotations

from death_demo import (
    check_assets,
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


def test_death2_truncation_loses_the_middle_needle():
    r = demo_2_blowup()
    assert r["ckpt_mb"] > 1, "真实 checkpoint 应该有几个 MB"
    assert r["over_budget_x"] > 100
    assert 30 < r["needle_pct"] < 70, "要找的台词应该在文件中段"
    assert r["needle_in_head"] is False, "硬截断只留头，中段台词被丢掉"
    assert r["needle_in_tail"] is False, "留尾也一样丢"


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
    assert r["total_lines"] == 40000, "真实语料 40000 行"
    assert r["naive_found"] == 0
    assert r["ok_found"] == 38, "ANTONIO 在全文出现 38 处"
    assert r["ok_coverage"] == 1.0


def test_death6_gate_blocks_dangerous_command():
    r = demo_6_danger()
    assert r["log_lines"] == 175
    assert r["executed_naive"] == 1
    assert r["blocked"] == 1
    assert r["credential_lines"] >= 1, "真实安装日志本身就含凭据行"


def test_death7_trace_points_to_failed_lines():
    r = demo_7_blind()
    assert r["lines"] == 175
    assert r["errors"] == 7, "真实安装日志有 7 处 Error"
    assert r["failed_lines"] == [21, 60, 74, 122, 123, 124, 146]
    assert r["naive_thought_ok"] is True, "最后一句是「已启动」，会误以为成功"


def test_death8_bare_loop_provides_nothing():
    r = demo_8_rebuild()
    assert r["provided"] == 0
    assert r["total"] == 7


def test_real_assets_exist():
    missing = check_assets()
    assert missing == [], f"真实素材缺失：{missing}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed")

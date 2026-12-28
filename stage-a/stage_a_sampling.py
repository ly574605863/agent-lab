"""阶段 A · 地基实验：模型为什么会「说」

这个实验不需要任何 API，用一个极小的字符级统计模型，
亲手看到三个 Agent 的地基概念：

1. token —— 模型看世界的基本单位
2. 概率分布 —— 模型每次输出的不是「确定的事实」，而是「下一个 token 的概率」
3. 采样 —— temperature / top-p 如何放大或抑制这种不确定性

运行：
    python stage_a_sampling.py
"""

from __future__ import annotations

import math
import random


# ---------------------------------------------------------------------------
# 一个极小的「模型」：从一句训练语料里数出字符转移频率
# ---------------------------------------------------------------------------

CORPUS = "the cat sat on the mat and the dog sat on the log"

# 词汇表：按字符切分，模拟 token 化（真实模型用的是 BPE 等子词切分）
VOCAB = sorted(set(CORPUS.replace(" ", "_")))  # 用 _ 代表空格，方便观察


def build_bigram(corpus: str) -> dict[str, dict[str, float]]:
    """统计「上一个字符 -> 下一个字符」的频率，当作一个粗糙的语言模型。

    真实 LLM 做的是同一件事的高维版本：给定前缀，输出下一个 token 的概率。
    """
    chars = list(corpus.replace(" ", "_"))
    counts: dict[str, dict[str, int]] = {}
    for prev, nxt in zip(chars, chars[1:]):
        counts.setdefault(prev, {})
        counts[prev][nxt] = counts[prev].get(nxt, 0) + 1

    probs: dict[str, dict[str, float]] = {}
    for prev, nxt_counts in counts.items():
        total = sum(nxt_counts.values())
        probs[prev] = {c: n / total for c, n in nxt_counts.items()}
    return probs


# ---------------------------------------------------------------------------
# 采样策略：temperature 和 top-p
# ---------------------------------------------------------------------------

def sample_greedy(probs: dict[str, float]) -> str:
    """贪心：永远选概率最高的 token（temperature = 0 的极限）。"""
    return max(probs, key=probs.get)


def sample_temperature(probs: dict[str, float], temperature: float) -> str:
    """按 temperature 缩放 logits 后采样。

    temperature 越低越接近贪心（确定），越高越接近均匀（随机、易幻觉）。
    """
    if temperature <= 0:
        return sample_greedy(probs)
    logits = {tok: math.log(p) / temperature for tok, p in probs.items()}
    # 数值稳定：减去最大值
    max_logit = max(logits.values())
    weights = {tok: math.exp(l - max_logit) for tok, l in logits.items()}
    total = sum(weights.values())
    r = random.random() * total
    for tok, w in weights.items():
        r -= w
        if r <= 0:
            return tok
    return max(weights, key=weights.get)  # 浮点兜底


def sample_top_p(probs: dict[str, float], top_p: float) -> str:
    """核采样：只从累计概率达到 top_p 的最小 token 集合里采样。

    动态截断长尾，既保留多样性，又避开低概率「幻觉」token。
    """
    ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    cumulative = 0.0
    pool: dict[str, float] = {}
    for tok, p in ordered:
        cumulative += p
        pool[tok] = p
        if cumulative >= top_p:
            break
    total = sum(pool.values())
    r = random.random() * total
    for tok, w in pool.items():
        r -= w
        if r <= 0:
            return tok
    return max(pool, key=pool.get)


def generate(model, start: str, steps: int, *, temperature: float = 1.0, top_p: float = 1.0, seed: int = 0) -> str:
    """从 start 开始，自回归生成 steps 个字符。"""
    rng_state = random.getstate()
    random.seed(seed)
    out = list(start.replace(" ", "_"))
    for _ in range(steps):
        nxt_probs = model.get(out[-1])
        if not nxt_probs:
            break  # 前缀没出现过，模型「卡住」——这对应真实模型的 OOV / 退化
        tok = sample_temperature(nxt_probs, temperature) if top_p >= 1.0 else sample_top_p(nxt_probs, top_p)
        out.append(tok)
    random.setstate(rng_state)
    return "".join(out).replace("_", " ")


def show_distribution(model, prefix: str) -> None:
    """展示「给定前缀，下一个 token 的概率分布」——这是本实验的核心观察。"""
    probs = model.get(prefix)
    if not probs:
        print(f"  P(next | '{prefix}') = （模型没见过这个前缀，无分布）")
        return
    ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    bar = "  " + "  ".join(f"{t!r}:{p:.2f}" for t, p in ordered)
    print(f"  P(next | '{prefix}') = {bar}")


def main() -> None:
    model = build_bigram(CORPUS)
    print("语料：", CORPUS)
    print("词表（模拟 token）：", VOCAB, "\n")

    print("【观察 1】模型输出的是「下一个 token 的概率分布」，不是确定事实：")
    show_distribution(model, "t")
    show_distribution(model, "h")
    show_distribution(model, "a")
    print()

    print("【观察 2】贪心 vs 不同 temperature 的采样（同样的前缀，不同的走向）：")
    print(f"  贪心      -> {generate(model, 'the', 6, temperature=0)}")
    print(f"  temp=0.5  -> {generate(model, 'the', 6, temperature=0.5)}")
    print(f"  temp=1.0  -> {generate(model, 'the', 6, temperature=1.0)}")
    print(f"  temp=2.0  -> {generate(model, 'the', 6, temperature=2.0)}")
    print()

    print("【观察 3】top-p 核采样，砍掉低概率长尾：")
    print(f"  top_p=0.5  -> {generate(model, 'the', 6, top_p=0.5)}")
    print(f"  top_p=0.9  -> {generate(model, 'the', 6, top_p=0.9)}")
    print()

    print("【观察 4】temperature 越高，同一个起点越「发散」，越容易出现语料里没有的随机序列（幻觉的雏形）：")
    for t in (0.5, 1.0, 2.0):
        samples = [generate(model, "th", 8, temperature=t, seed=s) for s in range(5)]
        print(f"  temp={t}: {samples}")


if __name__ == "__main__":
    main()

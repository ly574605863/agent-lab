"""自检：确认 .env 里的 DeepSeek Key 能用，并打印一次最小对话。

用法：
    python check_deepseek.py
    python check_deepseek.py --model deepseek-v4.1-flash-1214
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage-b"))

from stage_b_react import DEFAULT_BASE_URL, DEFAULT_MODEL, load_dotenv  # noqa: E402


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
    base = os.environ.get("DEEPSEEK_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    model = args.model or os.environ.get("DEEPSEEK_MODEL") or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL

    print(f"base_url : {base}")
    print(f"model    : {model}")
    print(f"api_key  : {'已配置 (len=' + str(len(key)) + ')' if key else '未配置'}")

    if not key or key.startswith("sk-你的"):
        print("\n✗ 还没填 Key：打开 agent-lab/.env，把 DEEPSEEK_API_KEY 换成真实值，保存后再运行。")
        return 1

    try:
        from openai import OpenAI
    except ImportError:
        print("\n✗ 缺少 openai 依赖：pip install openai")
        return 1

    client = OpenAI(api_key=key, base_url=base, timeout=60)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "回答两个字：你好"}],
            temperature=0,
            max_tokens=16,
        )
    except Exception as error:  # noqa: BLE001
        print(f"\n✗ 调用失败：{type(error).__name__}: {error}")
        return 1

    print(f"\n✓ 连通成功。模型回复：{resp.choices[0].message.content!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

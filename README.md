# Agent Lab

从零开始系统学习 AI Agent 的贯穿项目。跟着《Agent 系统学习路线》逐阶段推进，每阶段往里加一块能力，最终它是一个可评测、可观测、可续跑的生产级 Agent。

## 学习路线（五阶段）

| 阶段 | 主题 | 代码产出 |
|---|---|---|
| A 地基 | 模型为什么会「说」 | `stage-a/` 概率与采样实验 |
| B 心智模型 | Agent 到底是什么 | `stage-b/` 零框架 ReAct 循环 |
| C 能力构建 | 工具 / 上下文 / 记忆 / 规划 | `stage-c/` |
| D 工程化 | 框架 / 评测 / 生产化 | `stage-d/` |
| E 产出 | 融会贯通（元川纪行系列） | 文章 |

核心逻辑：**先写出一个能跑的 Agent，看它怎么死，再学每一层框架治好了哪种死法。**

## 目录结构

```
agent-lab/
├── stage-a/            # 阶段 A：模型地基实验
├── stage-b/            # 阶段 B：最小 ReAct Agent
├── stage-c/            # 阶段 C：工具/上下文/记忆/规划
├── stage-d/            # 阶段 D：框架/评测/生产化
├── evals/              # 贯穿全程的评测任务集
└── NOTES.md            # 每周实验记录：改了什么、指标多少、为什么
```

## 环境

- Python 3.11+
- 模型调用：OpenAI SDK 或本地模型（`OPENAI_API_KEY` 或 `OPENAI_BASE_URL` 指向本地服务）

```bash
pip install openai
cp .env.example .env   # 填入你的 API Key 或本地模型地址
```

## 学习原则

1. 先手写，再上框架
2. 一切改动必须过评测
3. 笔记按「概念 → 实验 → 结论」写
4. 先证明单 Agent 不够，再加多 Agent

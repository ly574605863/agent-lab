# Agent Lab 实验记录

> 原则：每做一次改动，记录「改了什么、指标变了多少、为什么」。这是评测意识的起点。

## 2026-12-28 · 初始化 + 阶段 A + 阶段 B

### 做了什么
- 初始化 `agent-lab` git 仓库（main 分支），从零起步。
- **阶段 A**（`stage-a/stage_a_sampling.py`）：字符级 bigram 模型，演示 token / 概率分布 / temperature / top-p 三个地基概念。无需 API。
- **阶段 B**（`stage-b/stage_b_react.py`）：零框架 ReAct Agent，`Agent = 模型 + 循环 + 工具 + 上下文`。模型抽象成 `LLM` 协议，可接真实 OpenAI 兼容 API，也可用 `MockLLM` 离线验证。

### 踩坑记录（重要）
**Bug：MockLLM 拿到工具结果后不收尾，死循环直到 max_steps 耗尽。**

- 现象：天气任务里 `search` 被反复调用 8 次（max_steps 耗尽），消息数 18 条。
- 根因：收尾判断逻辑放在「天气/计算」分支之后，而 `last_user` 始终是原始任务文本（含"天气"），永远命中调用工具的分支，走不到收尾分支。
- 修复：把「最后一条消息是 tool 就收尾」的判断提到最前面。
- 教训：**循环终止条件是 ReAct 最容易出错的地方。** 工具结果回喂后，模型必须有机会说"我不再需要工具了"，否则必然死循环。这对应学习路线阶段 B 自检里的「终止条件怎么设计」。

### 结果
- 阶段 A：观察到 temperature 越高越发散（幻觉雏形）、top-p 砍长尾。
- 阶段 B：三个任务（天气/计算/无需工具）均正确触发工具并收尾；5 个单元测试全过。

### 下一步
- 阶段 C1：加真实工具（读文件 / grep / 执行 Python）+ 最简 MCP server。
- 阶段 C2：上下文预算管理（`_fit_budget` 目前是字符估算，需升级）。

---

## 2026-12-28 · 阶段 B 补充：八种死法的可复现证据

### 做了什么
- 新增 `stage-b/death_demo.py`：把文章《一个能跑的循环，是怎么死的》里的八种死法做成 8 个可运行函数，**纯标准库、不需要 API Key、不执行危险命令**（`rm -rf` 只记录不执行）。
- 新增 `stage-b/test_death_demo.py`：8 个回归测试，把文章引用的每个数字锁住（改了代码就会红）。

### 实测数字（文章引用来源）
> 数据全部来自本机真实文件，不是合成字符串：nanoGPT `data/shakespeare_char/input.txt`
> （1,155,394 字符 / 40000 行 / 65 个唯一字符）、`out-shakespeare-char/ckpt.pt`（5,040,931 字节）、
> `mini_qwen/models/Qwen2.5-0.5B-Instruct/tokenizer.json`（7,334,926 字节）、
> `C:/Users/NickLi/agentteams-install.log`（175 行 / 9937 字节 / 7 处 Error）。

| 死法 | 复现结论（真实素材） |
|---|---|
| 一 上下文腐化 | 工具每次返回语料前 2000 字符，20 轮后 token 11 → 10156（预算 4000）；`_fit_budget` 裁剪后**最初 user 目标被丢掉** |
| 二 结果撑爆 | 真实 ckpt 4.81MB ≈ 126 万 token，超预算 210 倍；语料里选中的唯一台词在**第 20004 行、全文件 50.8% 处**，头尾硬截断都抓不到 |
| 三 子任务污染 | 20 段真实语料（26162 字符）堆进同一上下文，主任务 293 字符只占 1.11%；隔离后只回传 54 字符结论 → 占比 84.44% |
| 四 进程一挂 | 第 17/20 步崩溃：无 checkpoint 重跑 20 步；有 checkpoint 只补跑 3 步 |
| 五 做到一半迷路 | 40000 行语料找 38 处 `ANTONIO:`：只看开头 3 行 → 0 处（0%）；分 8 块逐块扫 → 38 处（100%） |
| 六 危险操作 | 175 行真实日志混入注入 → 裸循环执行 1 条危险命令；门禁拦下 1 条。**该日志本身还泄露 2 行凭据**（第 30 行自动生成密码、第 164 行 Dashboard 密码） |
| 七 看不见 | 日志最后一句是「=== AgentTeams 已启动 ===」→ 没 trace 以为成功；有 trace 定位到 7 处 Error（行 21/60/74/122/123/124/146） |
| 八 重写七遍 | 裸循环基础设施 0/7 项；真实 tokenizer.json 7.00MB ≈ 183 万 token |

### 一个发现
死法一最扎心：**用「丢最早消息」来省上下文，最先被丢的恰恰是最初的任务目标**。这直接说明「上下文只进不出」不是模型问题——是裁剪策略本身在删你的目标。

### 运行方式
```bash
python stage-b/death_demo.py            # 全部
python stage-b/death_demo.py --demo 1   # 单条
python stage-b/test_death_demo.py       # 9 个回归测试（含 1 条素材存在性检查）
```

### 素材路径可覆盖
`CORPUS_TXT` / `CKPT_PT` / `TOKENIZER_JSON` / `INSTALL_LOG` 四个环境变量可分别改路径；
`check_assets()` 在文件缺失时会在开头打印警告，demo 退化为占位数据。

### 为什么改成真实素材
用户反馈「测试数据不够真实」。改完后更有说服力：
- 死法二从「编了个 5.53MB 日志」变成「真的 4.81MB 的 ckpt.pt」；
- 死法五从「编 10 个假子任务」变成「在 40000 行真语料里找 38 处 ANTONIO」；
- 死法六、七从「编网页/编 8 步 trace」变成「真的安装日志，本来就有 7 处 Error、且本身泄露凭据」；
- 死法七新增一个真实反转：日志最后一句是「已启动」，所以没 trace 会误判成功。

---

## 2026-12-28 · 接真实 DeepSeek（阿里云百炼 OpenAI 兼容模式）

### 改了什么
- `stage_b_react.py`：
  - 新增 `load_dotenv()`（纯手写，不依赖 python-dotenv），自动读 `agent-lab/.env`
  - 新增 `_serialize_messages()`：把内部 dataclass 消息还原成 OpenAI 四段式 `user -> assistant(tool_calls) -> tool(tool_call_id) -> assistant` —— **原来直接过滤掉 tool/assistant.tool_calls 的写法，mock 能跑，真 API 必报错**
  - 新增 `_json()` 把工具参数序列化为 arguments 字符串
  - `_make_openai_llm()` 支持 DEEPSEEK_API_KEY / OPENAI_API_KEY / DASHSCOPE_API_KEY，base_url 默认阿里云百炼，模型默认 `deepseek-v4.1-flash-1214`
  - 工具补 `parameters()` JSON Schema（原来给模型的参数 schema 是空对象 `{}`，模型不知道要传 expression/query）
  - `main()` 加 `--model` 参数，打印当前模型
- 新增 `.env.example`（提交用）与 `.env`（本地，已 gitignore）
- 新增 `check_deepseek.py`：一条命令自检 Key 是否连通并打印一次最小对话

### 踩坑点（重要）
**mock 能跑、真 API 报错的第一大坑：消息格式。** 内部 `messages` 里 assistant 的 tool_calls 是 `ToolCall` dataclass、tool 消息带 `tool_call_id`，直接扔给 OpenAI 兼容 API 会因字段不认识而 400。必须序列化成 `{"role":"assistant","tool_calls":[{"id","type":"function","function":{"name","arguments"}}]}` 与 `{"role":"tool","tool_call_id":...,"content":...}`。这也是给「框架为什么存在」补的一个活证据。

### 待办
- 用户在 `.env` 填真实 Key 后：`python check_deepseek.py` → 再 `python stage-b/stage_b_react.py --task "北京今天天气怎么样"` 实测真模型走完循环。

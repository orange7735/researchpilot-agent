# ResearchPilot — Multi-Agent 深度调研与自动研报助手

面向 **AI 应用开发岗** 的第二个核心实战项目，与 [OpsPilot (Project_1)](../Project_1) 形成能力互补：聚焦 **Multi-Agent 分工协作、`asyncio` 并发限流、多源联网正文去噪、URL 真实性核验、Critic 反思打回（Reflection）与 SSE 流式看板**。

---

## 系统架构

```mermaid
flowchart TD
    User["Web UI / CLI 用户"] --> Planner["Planner Agent (JSON 拆题)"]
    Planner -->|Q1..Qn| Pool["asyncio.gather + Semaphore 并发调度"]
    Pool --> R1["Researcher 1..N (多源搜索 + HTML 正文去噪)"]
    R1 --> Writer["Writer Agent (综合撰写 + URL 白名单核验)"]
    Writer --> Critic{"Critic Agent (评分与缺口审查)"}
    Critic -->|不通过且未超轮次| Pool
    Critic -->|通过或达上限| Export["导出 Markdown & A4 PDF"]
```

详细模块设计与实现原理见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)，简历写法与面试问答见 [docs/RESUME_AND_INTERVIEW.md](docs/RESUME_AND_INTERVIEW.md)。

---

## 评测数据（并发加速与反思消融实验）

基于 [eval/eval_research_pilot.py](eval/eval_research_pilot.py) 的可复现评测结果（详见 [eval/EVAL_REPORT.md](eval/EVAL_REPORT.md)）：

| 评测维度 | 配置 / 模式 | 实测结果 |
| :--- | :--- | :--- |
| **异步并发调度**（4 路 150ms 任务） | `max_concurrency = 1`（串行） | `618ms` (`1.0x`) |
| **异步并发调度**（4 路 150ms 任务） | `max_concurrency = 2` | `303ms` (`2.0x`) |
| **异步并发调度**（4 路 150ms 任务） | `max_concurrency = 4` | **`160ms` (`4.0x`)** |
| **Critic 反思消融** | `without_critic` | 证据 `4` 条，质量评分 `6/10`，拦截伪造链接 `1` |
| **Critic 反思消融** | **`with_critic_reflection`** | 补查 `1` 轮（证据 `5` 条），质量评分 **`9/10`** |

---

## 效果展示

### Web 实时流水线控制台：多智能体并发拆解、Critic 审稿打回与报告预览
![ResearchPilot Web 控制台与对比报告](项目截图/屏幕截图%202026-12-25%20212105.png)

### Web 控制台：缺口核查矩阵与一键导出 Markdown / A4 PDF
![ResearchPilot 覆盖矩阵与 PDF 导出](项目截图/屏幕截图%202026-12-25%20212114.png)

---

## 目录结构

```text
Project_2/
├── learn/                   # 异步并发入门脚本 (01 ~ 02)
├── eval/                    # 并发与反思消融评测脚本与报告
├── docs/
│   ├── ARCHITECTURE.md      # Multi-Agent 架构与数据流文档
│   └── RESUME_AND_INTERVIEW.md  # 简历项目写法与面试问答
├── 项目截图/                 # Web 控制台实测截图
├── src/
│   ├── agents/              # Planner / Researcher / Writer / Critic / CitationVerifier
│   ├── tools/               # 多源联网搜索、HTML 清洗与 PDF 导出
│   ├── web/                 # FastAPI SSE 后端与实时流水线控制台
│   ├── pipeline.py          # Multi-Agent 编排与流式事件引擎
│   └── main.py              # Rich 命令行交互入口
└── tests/                   # 阶段 1~4 自动化单元测试
```

---

## 快速启动（Windows PowerShell）

```powershell
cd d:\智能体项目\Project_2

# 1. 创建并激活虚拟环境
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置 DeepSeek API Key（可直接复用 Project_1 的 .env）
Copy-Item ..\Project_1\.env .env

# 4. 运行全部单元测试 & 评测脚本
pytest -v
py -m eval.eval_research_pilot

# 5A. 启动 Web 流式控制台（推荐，浏览器访问 http://127.0.0.1:8001）
py -m src.web.app

# 5B. 或启动命令行版
py -m src.main
```

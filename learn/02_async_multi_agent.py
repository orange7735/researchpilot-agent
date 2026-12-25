# 第 2 步：用真正的 DeepSeek 模型体验 Multi-Agent 并发调研
# 角色分工：1 个 Planner（规划拆题） -> 3 个 Researcher（同时并发调研）

import asyncio
import json
import os
import time
from dotenv import load_dotenv
from openai import AsyncOpenAI  # 注意：这次用 AsyncOpenAI 异步客户端

load_dotenv()


async def planner_agent(client, topic):
    print(f"[Planner] 正在把大主题拆解成 3 个子问题: {topic}")
    resp = await client.chat.completions.create(
        model="deepseek-chat",
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "你是调研规划师。请把用户的研究主题拆成正好 3 个互不重复的子问题，"
                    '严格按 JSON 返回：{"sub_questions": ["问题1", "问题2", "问题3"]}'
                ),
            },
            {"role": "user", "content": topic},
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    return data["sub_questions"]


async def researcher_agent(client, semaphore, index, sub_question):
    # semaphore 就像“限流闸门”，限制同时最多只有几个研究员发请求
    async with semaphore:
        print(f"  [Researcher-{index}] 出发调研: {sub_question}")
        t0 = time.perf_counter()
        resp = await client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "你是技术研究员，请用 3 句话简洁客观地回答这个子问题，突出核心事实与优缺点。",
                },
                {"role": "user", "content": sub_question},
            ],
        )
        elapsed = time.perf_counter() - t0
        print(f"  [Researcher-{index}] 完成 ({elapsed:.2f}s): {sub_question}")
        return {"question": sub_question, "answer": resp.choices[0].message.content}


async def main():
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key or api_key == "your_deepseek_api_key_here":
        print("请先在 Project_2/.env 中填入 DEEPSEEK_API_KEY（可以直接从 Project_1/.env 复制）。")
        return

    client = AsyncOpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    topic = "对比 2026 年主流大模型应用编排方案（手写 ReAct 循环 vs LangGraph vs MCP）"

    t_start = time.perf_counter()
    sub_questions = await planner_agent(client, topic)
    print(f"[Planner] 拆解完成，共 {len(sub_questions)} 个子问题。\n")

    # 最多允许 3 个 Researcher 同时并发请求
    semaphore = asyncio.Semaphore(3)
    tasks = []
    for idx, q in enumerate(sub_questions, start=1):
        tasks.append(researcher_agent(client, semaphore, idx, q))

    # 同时并发跑 3 个 Researcher，并收集全部结果
    findings = await asyncio.gather(*tasks)

    print(f"\n=== 全部并发调研完成！总耗时: {time.perf_counter() - t_start:.2f} 秒 ===")
    for item in findings:
        print(f"\n【{item['question']}】\n{item['answer']}")


if __name__ == "__main__":
    asyncio.run(main())

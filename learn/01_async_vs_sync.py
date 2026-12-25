# 第 1 步（核心新概念）：为什么多智能体一定要学 asyncio 异步并发？
# 目标：不连大模型、不装新包，亲眼对比“一个一个排队查”和“多个智能体同时查”的耗时差距。

import asyncio
import time


# --- 方式 A：同步串行（以前 Project_1 的排队模式） ---
def sync_research(sub_topic):
    print(f"  [串行] 开始调研: {sub_topic}")
    time.sleep(1)  # 模拟：查网页 + 等大模型总结，耗时 1 秒
    print(f"  [串行] 完成调研: {sub_topic}")
    return f"{sub_topic} 的调研结论"


# --- 方式 B：异步并发（多个 Researcher 智能体同时出发） ---
async def async_research(sub_topic):
    print(f"  [并发] 开始调研: {sub_topic}")
    await asyncio.sleep(1)  # 注意这里用 await asyncio.sleep，等待时把电脑让给别人用
    print(f"  [并发] 完成调研: {sub_topic}")
    return f"{sub_topic} 的调研结论"


async def main():
    topics = ["子问题1: 检索性能对比", "子问题2: 部署复杂度", "子问题3: 社区生态"]

    print("=== 测试 1：同步串行（1 个智能体跑 3 趟） ===")
    t1 = time.perf_counter()
    sync_results = []
    for topic in topics:
        sync_results.append(sync_research(topic))
    print(f"串行总耗时: {time.perf_counter() - t1:.2f} 秒\n")

    print("=== 测试 2：异步并发（3 个智能体同时出发） ===")
    t2 = time.perf_counter()
    # asyncio.gather 会把 3 个任务同时发出去，等全部回来后汇总结果
    async_results = await asyncio.gather(
        async_research(topics[0]),
        async_research(topics[1]),
        async_research(topics[2]),
    )
    print(f"并发总耗时: {time.perf_counter() - t2:.2f} 秒\n")
    print("汇总结果数量:", len(async_results))


if __name__ == "__main__":
    asyncio.run(main())

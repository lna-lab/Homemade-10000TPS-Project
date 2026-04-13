"""Benchmark MiniMax-M2.7 NVFP4 throughput at various concurrency levels.

Usage:
    python bench.py --url http://localhost:8040 --model minimax-m27-nvfp4
"""

import asyncio
import aiohttp
import argparse
import json
import time


PROMPT = "Explain the concept of entropy in exactly 100 words."
MAX_TOKENS = 128


async def single_request(session, url, model):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.7,
    }
    t0 = time.monotonic()
    async with session.post(f"{url}/v1/chat/completions", json=payload) as resp:
        data = await resp.json()
    elapsed = time.monotonic() - t0
    tokens = data["usage"]["completion_tokens"]
    return tokens, elapsed


async def bench(url, model, concurrency, warmup=3):
    connector = aiohttp.TCPConnector(limit=concurrency)
    async with aiohttp.ClientSession(connector=connector) as session:
        # Warmup
        await asyncio.gather(*[single_request(session, url, model) for _ in range(warmup)])

        t0 = time.monotonic()
        tasks = [single_request(session, url, model) for _ in range(concurrency)]
        results = await asyncio.gather(*tasks)
        wall = time.monotonic() - t0

        total_tokens = sum(r[0] for r in results)
        tps = total_tokens / wall
        avg_latency = sum(r[1] for r in results) / len(results)
        return {
            "concurrency": concurrency,
            "throughput_tps": round(tps, 1),
            "wall_time_s": round(wall, 2),
            "avg_latency_s": round(avg_latency, 2),
            "total_tokens": total_tokens,
        }


async def main():
    parser = argparse.ArgumentParser(description="Benchmark vLLM throughput")
    parser.add_argument("--url", default="http://localhost:8040")
    parser.add_argument("--model", default="minimax-m27-nvfp4")
    parser.add_argument("--concurrencies", default="1,4,8,16,32,64,128,256,384,512,640,768,896,1024")
    args = parser.parse_args()

    concurrencies = [int(c) for c in args.concurrencies.split(",")]
    results = []

    for c in concurrencies:
        r = await bench(args.url, args.model, c)
        results.append(r)
        marker = " << 10K BREACHED!" if r["throughput_tps"] >= 10000 else ""
        print(f"c={c:4d}: {r['throughput_tps']:8.1f} tok/s  wall={r['wall_time_s']:.2f}s  lat={r['avg_latency_s']:.2f}s{marker}")

    print(f"\nPeak: {max(r['throughput_tps'] for r in results):,.1f} tok/s")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

#!/usr/bin/env python3
"""Reproducible llama-server benchmark. Python standard library only."""
import argparse
import concurrent.futures
import contextlib
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics as st
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
CASES = [("baseline", "short", 128, 1), ("long_input", "long", 128, 1),
         ("long_output", "short", 512, 1), ("parallel_2", "short", 128, 2),
         ("parallel_3", "short", 128, 3)]
METRICS = ["ttft_ms", "tpot_ms", "latency_ms", "output_tps", "decode_tps", "rss_peak_mib"]


def api(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


@contextlib.contextmanager
def server(args, kv, slots, label):
    cmd = [args.server, "-m", str(args.model), "--host", "127.0.0.1", "--port", str(args.port),
           "-ngl", "99", "-fa", "on", "-ctk", kv, "-ctv", kv,
           "-np", str(slots), "-c", str(4096 * slots), "--no-kv-unified",
           "--cache-ram", "0", "-t", "4", "-tb", "4", "-b", "2048", "-ub", "512", "-lv", "4"]
    logpath = args.out / f"server_{label}.log"
    with logpath.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(1200):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited: see {logpath}")
                try:
                    if api(args.port, "/health").get("status") == "ok":
                        break
                except Exception:
                    time.sleep(.1)
            else:
                raise TimeoutError(f"Server startup: see {logpath}")
            yield proc, cmd
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def make_prompts(port, out):
    # Token arrays avoid hidden chat templates and give exactly 100/3072 input tokens.
    head = "Write a detailed technical explanation of how an inference server processes language model requests. "
    passage = ("A server receives a fixed prompt, tokenizes the input, computes attention, "
               "and generates output tokens sequentially. We measure latency and throughput "
               "under controlled conditions. Discuss memory, batching, caching, and scheduling. ")
    all_tokens = api(port, "/tokenize", {"content": head + passage * 180,
                                         "add_special": True})["tokens"]
    prompts = {key: all_tokens[:n] for key, n in [("short", 100), ("long", 3072)]}
    for key, ids in prompts.items():
        assert len(ids) == {"short": 100, "long": 3072}[key]
        text = api(port, "/detokenize", {"tokens": ids})["content"]
        (out / f"prompt_{key}.txt").write_text(text)
    (out / "prompts.json").write_text(json.dumps(prompts, indent=2))
    return prompts


class RSS:
    def __init__(self, pid):
        self.pid, self.samples, self.stop = pid, [], threading.Event()

    def sample(self):
        try:
            self.samples.append(float(command("ps", "-o", "rss=", "-p", str(self.pid))) / 1024)
        except (ValueError, subprocess.CalledProcessError):
            pass

    def loop(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(.1)

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.sample()


def request(port, prompt, n, cache, slot, barrier):
    body = {"prompt": prompt, "n_predict": n, "temperature": 0, "seed": 42,
            "stream": True, "cache_prompt": cache, "ignore_eos": True,
            "return_tokens": True, "id_slot": slot}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    barrier.wait()
    start = time.perf_counter()
    events, final = [], None
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            data = json.loads(line[6:])
            now = time.perf_counter()
            if "error" in data:
                raise RuntimeError(data)
            # Empty text can still represent a real special/output token.
            if not data.get("stop") and (data.get("tokens") or data.get("content")):
                events.append({"ms": (now - start) * 1000, "tokens": data.get("tokens", []),
                               "content": data.get("content", "")})
            if data.get("stop"):
                final = data
    end = time.perf_counter()
    if final is None or not events:
        raise RuntimeError("Missing final SSE event or output token timestamps")
    count = final["tokens_predicted"]
    if count != n or len(events) != n:
        raise RuntimeError(f"Expected {n} tokens/events, got {count}/{len(events)}")
    ttft = events[0]["ms"]
    decode_ms = events[-1]["ms"] - ttft
    latency = (end - start) * 1000
    return {"ttft_ms": ttft, "tpot_ms": decode_ms / (count - 1),
            "latency_ms": latency, "output_tps": count / (latency / 1000),
            "decode_tps": (count - 1) / (decode_ms / 1000), "output_tokens": count,
            "input_tokens": len(prompt), "end_clock": end, "start_clock": start,
            "events": events, "server_final": final}


def batch(args, proc, prompt, n, concurrency, cache):
    barrier = threading.Barrier(concurrency + 1)
    with RSS(proc.pid) as memory, concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        futures = [pool.submit(request, args.port, prompt, n, cache, i, barrier)
                   for i in range(concurrency)]
        batch_start = time.perf_counter()
        barrier.wait()
        rows = [f.result() for f in futures]
    duration = max(r["end_clock"] for r in rows) - batch_start
    throughput = sum(r["output_tokens"] for r in rows) / duration
    for r in rows:
        r.update(rss_before_mib=memory.samples[0], rss_after_mib=memory.samples[-1],
                 rss_peak_mib=max(memory.samples), batch_duration_s=duration,
                 batch_throughput_tps=throughput)
        del r["start_clock"], r["end_clock"]
    return rows


def percentile(values, p):
    values = sorted(values)
    k = (len(values) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(out):
    rows = [json.loads(s) for s in (out / "requests.jsonl").read_text().splitlines()]
    flat = [{k: v for k, v in r.items() if k not in ("events", "server_final")}
            | {"prompt_processed": r["server_final"].get("timings", {}).get("prompt_n"),
               "cached_tokens": r["server_final"].get("timings", {}).get("cache_n"),
               "server_decode_tps": r["server_final"].get("timings", {}).get("predicted_per_second")}
            for r in rows]
    write_csv(out / "requests.csv", flat)
    summaries = []
    for kv in dict.fromkeys(r["kv"] for r in rows):
        for case in [c[0] for c in CASES]:
            group = [r for r in rows if r["kv"] == kv and r["case"] == case]
            if not group:
                continue
            s = {"kv": kv, "case": case, "input_tokens": group[0]["input_tokens"],
                 "output_tokens": group[0]["output_tokens"], "concurrency": group[0]["concurrency"],
                 "requests": len(group), "repeats": len(set(r["repeat"] for r in group))}
            for metric in METRICS:
                vals = [r[metric] for r in group]
                s.update({f"{metric}_mean": st.mean(vals), f"{metric}_median": st.median(vals),
                          f"{metric}_p50": percentile(vals, .5), f"{metric}_p95": percentile(vals, .95)})
            batches = [next(r["batch_throughput_tps"] for r in group if r["repeat"] == rep)
                       for rep in sorted(set(r["repeat"] for r in group))]
            s.update(batch_throughput_tps_mean=st.mean(batches), batch_throughput_tps_median=st.median(batches))
            summaries.append(s)
    write_csv(out / "summary.csv", summaries)
    cache = [r for r in flat if r["case"] == "prompt_cache"]
    if cache:
        write_csv(out / "prompt_cache.csv", cache)
    return summaries, flat


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--server", default=shutil.which("llama-server") or "llama-server")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--port", type=int, default=18088)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.repeats < 3:
        p.error("At least three repeats required")
    args.model = args.model.expanduser().resolve()
    if not args.model.is_file():
        p.error("GGUF file does not exist")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "requests.jsonl").exists():
        p.error("Output already contains measurements; use a different --out directory")
    # Refuse to accidentally benchmark a different server already using this port.
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    sha = hashlib.sha256()
    with args.model.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            sha.update(block)
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "model_file": str(args.model), "model_sha256": sha.hexdigest(),
                "model_bytes": args.model.stat().st_size, "engine": command(args.server, "--version"),
                "python": platform.python_version(), "platform": platform.platform(),
                "cpu": command("sysctl", "-n", "machdep.cpu.brand_string"),
                "memory_bytes": int(command("sysctl", "-n", "hw.memsize")),
                "logical_cpus": os.cpu_count(), "commands": []}
    prompts = None
    for kv in ("f16", "q8_0"):
        # A fresh server for each point prevents cross-experiment prompt reuse.
        for case, length, n, slots in CASES + [("prompt_cache", "long", 128, 1)]:
            print(f"Starting {kv} / {case}", flush=True)
            with server(args, kv, slots, f"{kv}_{case}") as (proc, cmd):
                metadata["commands"].append({"kv": kv, "case": case, "argv": cmd})
                (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2))
                if prompts is None:
                    prompts = make_prompts(args.port, args.out)
                # Unmeasured warmup, unrelated prompt; does not warm the long prompt cache.
                api(args.port, "/completion", {"prompt": "Warm up the inference engine.",
                    "n_predict": 16, "temperature": 0, "ignore_eos": True, "cache_prompt": False})
                for rep in range(1, args.repeats + 1):
                    measured = batch(args, proc, prompts[length], n, slots, case == "prompt_cache")
                    with (args.out / "requests.jsonl").open("a") as f:
                        for idx, row in enumerate(measured):
                            row.update(kv=kv, case=case, repeat=rep, request=idx,
                                       concurrency=slots, cache_prompt=case == "prompt_cache")
                            f.write(json.dumps(row) + "\n")
                    print(f"  repeat {rep}: TTFT median {st.median(r['ttft_ms'] for r in measured):.1f} ms, "
                          f"throughput {measured[0]['batch_throughput_tps']:.1f} tok/s", flush=True)
    summarize(args.out)
    print(f"Done: {args.out / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()

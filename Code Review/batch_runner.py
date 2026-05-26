#!/usr/bin/env python3
"""
一键链式调度器：按顺序跑完所有模型，一个完成后自动启动下一个。
用法: python3 batch_runner.py
中途中断可重跑，会自动跳过已完成的模型。
"""
import csv
import subprocess
import time
import os
import sys
import re

BASE_DIR = "/home/LLM for IaC/data/iac_eval"
API_BASE = "https://aiping.cn/api/v1"
API_KEY = "QC-3a666e907404a3b852074856f42ec300-76d2d2179bad80ab18d42dfdfe0244ed"

MODELS = [
    "DeepSeek-V3.2",
    "GLM-4.5-Air",
    "Claude-Opus-4.6",
    "Claude-Sonnet-4",
    "MiMo-V2-Flash",
    "Doubao-Seed-2.0-pro",
    "Kimi-K2.6",
    "Step-3.5-Flash",
    "Qwen3.5-122B-A10B",
    "Qwen3.5-397B-A17B",
]


def csv_path(model):
    safe = re.sub(r'[^a-zA-Z0-9_-]', '_', model)
    return os.path.join(BASE_DIR, f"{safe}_eval_results.csv")


def progress_path(model):
    safe = re.sub(r'[^a-zA-Z0-9_-]', '_', model)
    return os.path.join(BASE_DIR, f"{safe}_progress.json")


def count_done(model):
    """Count unique sample indices completed for this model."""
    path = csv_path(model)
    if not os.path.exists(path):
        return 0
    try:
        with open(path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            indices = set()
            for row in reader:
                idx = row.get('index', '')
                if idx:
                    indices.add(idx)
            return len(indices)
    except Exception:
        return 0


def is_model_running(model):
    try:
        r = subprocess.run(
            ["pgrep", "-f", f"python3.*tfsec_eval.py.*--model {model}"],
            capture_output=True, text=True, timeout=5
        )
        return r.returncode == 0
    except:
        return False


def start_model(model):
    safe = re.sub(r'[^a-zA-Z0-9_-]', '_', model)
    log = os.path.join(BASE_DIR, f"{safe}_scan.log")
    cmd = (
        f"cd '{BASE_DIR}' && nohup python3 tfsec_eval.py "
        f"--model '{model}' "
        f"--base-url '{API_BASE}' "
        f"--api-key '{API_KEY}' "
        f"--max-tokens 8192 "
        f"> '{log}' 2>&1 &"
    )
    subprocess.run(cmd, shell=True, capture_output=True)
    print(f"[{time.strftime('%H:%M:%S')}] ▶ Started: {model}")
    sys.stdout.flush()


def main():
    print("=" * 60)
    print("Batch Runner — 一键顺序跑完所有模型")
    print(f"共 {len(MODELS)} 个模型，自动排队执行")
    print("=" * 60)

    while True:
        all_done = True
        for i, model in enumerate(MODELS):
            done = count_done(model)
            running = is_model_running(model)

            if done >= 458:
                print(f"  ✅ {model} — 已完成")
                continue

            all_done = False

            if running:
                print(f"  ⏳ {model} — {done}/458 (运行中)")
                break  # wait for current to finish

            # Not done, not running: need to start
            # But only if previous model is done
            if i > 0:
                prev_done = count_done(MODELS[i - 1]) >= 458
                if not prev_done:
                    print(f"  ⏳ 等待 {MODELS[i-1]} 完成...")
                    break

            print(f"  ▶ 启动 {model} (已有 {done}/458)")
            start_model(model)
            break  # start one at a time, re-check next loop

        if all_done:
            print(f"\n[{time.strftime('%H:%M:%S')}] 🎯 全部 {len(MODELS)} 个模型完成！")
            break

        time.sleep(30)  # check every 30 seconds


if __name__ == '__main__':
    main()

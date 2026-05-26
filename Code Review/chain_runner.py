#!/usr/bin/env python3
"""
Chain runner: runs model scans one at a time on the aiping platform.
Waits for current model to finish before starting the next.
"""
import csv
import subprocess
import time
import os
import sys

BASE_DIR = "/home/LLM for IaC/data/iac_eval"
API_BASE = "https://aiping.cn/api/v1"
API_KEY = "QC-3a666e907404a3b852074856f42ec300-76d2d2179bad80ab18d42dfdfe0244ed"

MODELS = [
    "DeepSeek-V4-Flash",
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
    "GPT-4o",
    "GPT-4.1-Mini",
    "Gemini-2.5-Flash",
    "Gemini-2.5-Pro",
    "Gemini-2.0-Flash",
    "Kimi-K2-Instruct",
    "DeepSeek-V3",
]


def safe_name(model):
    import re
    return re.sub(r'[^a-zA-Z0-9_-]', '_', model)


def count_completed(model):
    """Count unique sample indices in the eval CSV for this model."""
    safe = safe_name(model)
    csv_path = os.path.join(BASE_DIR, f"{safe}_eval_results.csv")
    if not os.path.exists(csv_path):
        return 0
    try:
        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            indices = set()
            for row in reader:
                indices.add(row.get('index', ''))
        return len(indices)
    except Exception:
        return 0


def is_running(model):
    """Check if a tfsec_eval process for this model is running."""
    try:
        result = subprocess.run(
            ["pgrep", "-f", f"tfsec_eval.py.*--model {model}"],
            capture_output=True, text=True, timeout=5
        )
        return result.returncode == 0
    except Exception:
        return False


def start_model(model):
    """Launch a model scan in background."""
    safe = safe_name(model)
    log_path = os.path.join(BASE_DIR, f"{safe}_scan.log")
    cmd = [
        "nohup", "python3", "tfsec_eval.py",
        "--model", model,
        "--base-url", API_BASE,
        "--api-key", API_KEY,
        "--max-tokens", "8192",
        ">", log_path, "2>&1", "&"
    ]
    shell_cmd = f"cd '{BASE_DIR}' && nohup python3 tfsec_eval.py --model '{model}' --base-url '{API_BASE}' --api-key '{API_KEY}' --max-tokens 8192 > '{log_path}' 2>&1 &"
    subprocess.run(shell_cmd, shell=True, capture_output=True, text=True)
    print(f"[{time.strftime('%H:%M:%S')}] Started: {model}")
    sys.stdout.flush()


def main():
    print(f"Chain scheduler started. Monitoring {len(MODELS)} models.")
    print(f"Models: {', '.join(MODELS)}")
    sys.stdout.flush()

    while True:
        for i, model in enumerate(MODELS):
            completed = count_completed(model)
            running = is_running(model)

            if completed >= 458:
                continue  # already done, skip

            if running:
                print(f"[{time.strftime('%H:%M:%S')}] {model}: {completed}/458 (running)")
                sys.stdout.flush()
                break  # don't start next while current is running

            # Not done, not running → needs to be started
            # But only start if previous models are all done
            if i > 0:
                prev_model = MODELS[i - 1]
                prev_done = count_completed(prev_model) >= 458
                if not prev_done:
                    # Previous not done yet, wait
                    break

            # Check if we already started this one before (has partial results)
            if completed > 0:
                print(f"[{time.strftime('%H:%M:%S')}] {model}: {completed}/458 (resuming)")
            else:
                print(f"[{time.strftime('%H:%M:%S')}] {model}: {completed}/458 (fresh start)")

            start_model(model)
            break  # start one at a time

        # Check if all done
        all_done = all(count_completed(m) >= 458 for m in MODELS)
        if all_done:
            print(f"\n[{time.strftime('%H:%M:%S')}] All {len(MODELS)} models complete!")
            break

        time.sleep(60)  # check every 60 seconds


if __name__ == '__main__':
    main()

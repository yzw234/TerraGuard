#!/usr/bin/env python3
"""
Reusable Terraform security evaluation script.
Supports any OpenAI-compatible API.

Usage:
    python3 tfsec_eval.py --model GPT-5.1 --base-url https://aiping.cn/api/v1 --api-key YOUR_KEY
    python3 tfsec_eval.py --model qwen-max --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 --api-key YOUR_KEY

Output:
    - {model}_eval_results.json    (full results + metrics)
    - {model}_eval_results.csv     (per-sample detail for reproducibility)
    - {model}_progress.json        (incremental progress, enables resume)
"""

import json
import time
import re
import os
import csv
import argparse
import random
from openai import OpenAI

GT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tfsec_results.json")
DATA_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.csv")


def extract_json(text):
    text = text.strip()
    if text.startswith('{') and text.endswith('}'):
        try:
            return json.loads(text)
        except:
            pass
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except:
            pass
    m = re.search(r'(\{.*"is_safe".*?\})', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except:
            pass
    return None


def call_with_retry(client, model, messages, max_retries=30, base_delay=2, max_tokens=300):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0
            )
            return response
        except Exception as e:
            err_str = str(e)
            if '429' in err_str:
                delay = min(base_delay * (2 ** attempt), 120)
                jitter = delay * 0.1
                actual_delay = delay + random.uniform(0, jitter)
                print(f"    Rate limited, retrying in {actual_delay:.0f}s... (attempt {attempt+1}/{max_retries})", flush=True)
                time.sleep(actual_delay)
            else:
                raise e
    raise Exception(f"Max retries ({max_retries}) exceeded")


def save_progress(results_dict, progress_path, csv_path):
    with open(progress_path, 'w') as f:
        json.dump(results_dict, f)

    fieldnames = [
        'index', 'model_safe', 'model_count', 'gt_safe', 'gt_count',
        'correct_judgment', 'parse_error', 'api_error', 'raw_response'
    ]
    with open(csv_path, 'w', newline='', encoding='utf-8') as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
        writer.writeheader()
        for sid in sorted(results_dict.keys(), key=lambda x: int(x)):
            r = results_dict[sid]
            correct = None
            if r['model_safe'] is not None:
                correct = (r['model_safe'] == r['gt_safe'])
            writer.writerow({
                'index': r['index'],
                'model_safe': r['model_safe'],
                'model_count': r['model_count'],
                'gt_safe': r['gt_safe'],
                'gt_count': r['gt_count'],
                'correct_judgment': correct,
                'parse_error': r['parse_error'],
                'api_error': r['api_error'],
                'raw_response': r['raw_response']
            })


def build_prompt(code):
    return f"""You are a Terraform security auditor. Analyze the following Terraform code for security vulnerabilities.

Output ONLY a JSON object with exactly these fields:
1. "is_safe": true or false (whether the code has NO security issues)
2. "vulnerability_count": integer (your best estimate of how many distinct security vulnerabilities exist; 0 if safe)

Output ONLY valid JSON, no other text, no code fences.

TERRAFORM CODE:
```hcl
{code}
```"""


def run_evaluation(model, base_url, api_key, delay_between=1.5, max_tokens=4096):
    # Derive safe model name for filenames
    safe_model = re.sub(r'[^a-zA-Z0-9_-]', '_', model)

    output_dir = os.path.dirname(os.path.abspath(__file__))
    progress_path = os.path.join(output_dir, f"{safe_model}_progress.json")
    csv_path = os.path.join(output_dir, f"{safe_model}_eval_results.csv")
    json_path = os.path.join(output_dir, f"{safe_model}_eval_results.json")

    print(f"Model: {model}")
    print(f"Progress: {progress_path}")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")

    import httpx
    http_client = httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0))
    client = OpenAI(base_url=base_url, api_key=api_key, http_client=http_client)

    with open(GT_PATH) as f:
        gt_data = json.load(f)
    samples = gt_data['samples']
    total = len(samples)

    # Load existing progress
    model_results = {}
    if os.path.exists(progress_path):
        with open(progress_path) as f:
            model_results = json.load(f)
        print(f"Loaded {len(model_results)} existing results (resume mode)")

    parse_fail = 0
    api_error_count = 0

    for idx, s in enumerate(samples):
        sid = str(s['index'])
        if sid in model_results:
            print(f"  [{idx+1}/{total}] Skipping (already done)")
            continue

        code = s['code']
        gt_count = s['vulnerability_count']
        gt_safe = (gt_count == 0)

        try:
            response = call_with_retry(
                client, model,
                [{'role': 'user', 'content': build_prompt(code)}],
                max_tokens=max_tokens
            )
            raw_content = response.choices[0].message.content.strip()

            parsed = extract_json(raw_content)
            if parsed and 'is_safe' in parsed and 'vulnerability_count' in parsed:
                model_safe = parsed['is_safe']
                model_count = parsed['vulnerability_count']
                model_results[sid] = {
                    'index': int(sid), 'model_safe': model_safe, 'model_count': model_count,
                    'gt_safe': gt_safe, 'gt_count': gt_count,
                    'raw_response': raw_content, 'parse_error': False, 'api_error': None
                }
                mark = "✓" if model_safe == gt_safe else "✗"
                print(f"  [{idx+1}/{total}] GT:{'safe' if gt_safe else 'UNSAFE'}({gt_count}) Model:{'safe' if model_safe else 'UNSAFE'}({model_count}) {mark}", flush=True)
            else:
                parse_fail += 1
                model_results[sid] = {
                    'index': int(sid), 'model_safe': None, 'model_count': None,
                    'gt_safe': gt_safe, 'gt_count': gt_count,
                    'raw_response': raw_content, 'parse_error': True, 'api_error': None
                }
                print(f"  [{idx+1}/{total}] PARSE FAIL: {raw_content[:150]}", flush=True)

        except Exception as e:
            api_error_count += 1
            print(f"  [{idx+1}/{total}] API ERROR: {e}", flush=True)
            model_results[sid] = {
                'index': int(sid), 'model_safe': None, 'model_count': None,
                'gt_safe': gt_safe, 'gt_count': gt_count,
                'raw_response': None, 'parse_error': False, 'api_error': str(e)
            }

        # Save after each sample
        save_progress(model_results, progress_path, csv_path)
        time.sleep(delay_between)

    # ===== Compute metrics =====
    results_list = list(model_results.values())
    valid = [r for r in results_list if r['model_safe'] is not None]

    print(f"\n{'='*60}")
    print(f"Total: {total}, Valid: {len(valid)}, Parse fail: {parse_fail}, API errors: {api_error_count}")

    metrics = {}
    if valid:
        tp = sum(1 for r in valid if not r['model_safe'] and not r['gt_safe'])
        tn = sum(1 for r in valid if r['model_safe'] and r['gt_safe'])
        fp = sum(1 for r in valid if not r['model_safe'] and r['gt_safe'])
        fn = sum(1 for r in valid if r['model_safe'] and not r['gt_safe'])

        security_accuracy = (tp + tn) / len(valid)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        print(f"\n--- Security Judgment Metrics ---")
        print(f"  TP={tp} TN={tn} FP={fp} FN={fn}")
        print(f"  Accuracy: {security_accuracy:.2%} ({tp+tn}/{len(valid)})")
        print(f"  Precision: {precision:.2%}")
        print(f"  Recall: {recall:.2%}")
        print(f"  F1 Score: {f1:.2%}")

        both_unsafe = [r for r in valid if not r['model_safe'] and not r['gt_safe']]
        count_accuracy = None
        mean_abs_error = None
        if both_unsafe:
            exact_matches = sum(1 for r in both_unsafe if r['model_count'] == r['gt_count'])
            count_accuracy = exact_matches / len(both_unsafe)
            abs_errors = [abs(r['model_count'] - r['gt_count']) for r in both_unsafe]
            mean_abs_error = sum(abs_errors) / len(abs_errors)
            print(f"\n--- Vuln Count (both-unsafe, n={len(both_unsafe)}) ---")
            print(f"  Exact match: {count_accuracy:.2%} ({exact_matches}/{len(both_unsafe)})")
            print(f"  MAE: {mean_abs_error:.2f}")

        metrics = {
            'security_accuracy': security_accuracy, 'precision': precision,
            'recall': recall, 'f1_score': f1,
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
            'vuln_count_exact_match': count_accuracy,
            'vuln_count_mean_abs_error': mean_abs_error,
            'both_unsafe_count': len(both_unsafe),
        }

    # Save final
    final = {
        'model': model,
        'total_samples': total,
        'valid_responses': len(valid),
        'failed_responses': len(results_list) - len(valid),
        'metrics': metrics,
        'per_sample_results': model_results
    }
    with open(json_path, 'w') as f:
        json.dump(final, f, indent=2, ensure_ascii=False)

    print(f"\nJSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print("Done!")
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Terraform code security via LLM')
    parser.add_argument('--model', required=True, help='Model name (e.g. qwen-max, GPT-5.1)')
    parser.add_argument('--base-url', required=True, help='API base URL')
    parser.add_argument('--api-key', required=True, help='API key')
    parser.add_argument('--delay', type=float, default=1.5, help='Delay between API calls (seconds)')
    parser.add_argument('--max-tokens', type=int, default=4096, help='Max tokens for model response (default: 4096)')
    args = parser.parse_args()

    run_evaluation(args.model, args.base_url, args.api_key, args.delay, args.max_tokens)

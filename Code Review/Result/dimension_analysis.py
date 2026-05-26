#!/usr/bin/env python3
"""
Break down iac_eval benchmark by 3 dimensions: LOC, Resource Count, Difficulty.
For each dimension bin, compute Acc, AvgGT-Vul, MAE for all completed models.
Output: LaTeX table fragments + summary JSON.
"""
import json
import re
import os
import glob

BASE_DIR = "/home/LLM for IaC/data/iac_eval"
GT_PATH = os.path.join(BASE_DIR, "tfsec_results.json")

# Load ground truth
with open(GT_PATH) as f:
    gt_data = json.load(f)
samples = gt_data['samples']

# ===== Helper: bin definitions =====
def loc_bin(loc):
    if loc <= 20:   return "≤20"
    if loc <= 60:   return "21-60"
    if loc <= 120:  return "61-120"
    return ">120"

def res_bin(n):
    if n == 1:    return "1"
    if n <= 3:    return "2-3"
    if n <= 7:    return "4-7"
    return ">7"

def diff_bin(d):
    return str(d)  # 1-6

# Compute per-sample metadata
sample_meta = {}
for s in samples:
    idx = s['index']
    code = s['code']
    loc = code.count('\n') + 1
    n_resources = len(re.findall(r'resource\s+"([^"]+)"\s+"([^"]+)"\s*\{', code))
    if n_resources == 0:
        n_resources = 1  # at minimum 1 resource
    sample_meta[str(idx)] = {
        'loc': loc,
        'loc_bin': loc_bin(loc),
        'n_res': n_resources,
        'res_bin': res_bin(n_resources),
        'difficulty': s['difficulty'],
        'diff_bin': diff_bin(s['difficulty']),
    }

# ===== Load all model results =====
model_results = {}
for json_path in sorted(glob.glob(os.path.join(BASE_DIR, "*_eval_results.json"))):
    model_name = os.path.basename(json_path).replace("_eval_results.json", "")
    # Readable name mapping
    display = model_name
    name_map = {
        'gpt51': 'GPT-5.1',
        'qwen2_5-7b-instruct': 'Qwen2.5-7B',
        'qwen2_5-14b-instruct': 'Qwen2.5-14B',
        'qwen2_5-32b-instruct': 'Qwen2.5-32B',
        'qwen2_5-72b-instruct': 'Qwen2.5-72B',
        'qwen-max': 'Qwen-Max',
        'DeepSeek-V4-Flash': 'DeepSeek-V4-Flash',
        'DeepSeek-V3_2': 'DeepSeek-V3.2',
        'GLM-4_5-Air': 'GLM-4.5-Air',
        'Claude-Opus-4_6': 'Claude-Opus-4.6',
        'Claude-Sonnet-4': 'Claude-Sonnet-4',
        'MiMo-V2-Flash': 'MiMo-V2-Flash',
        'Doubao-Seed-2_0-pro': 'Doubao-Seed-2.0-pro',
    }
    display = name_map.get(model_name, model_name)

    with open(json_path) as f:
        data = json.load(f)

    per_sample = data.get('per_sample_results', {})
    model_results[display] = per_sample

# ===== Compute metrics per bin =====
def compute_metrics(results_subset):
    """Compute Acc, AvgGT-Vul, MAE from a list of result dicts."""
    if not results_subset:
        return None

    valid = [r for r in results_subset if r.get('model_safe') is not None]
    if not valid:
        return None

    tp = sum(1 for r in valid if not r['model_safe'] and not r['gt_safe'])
    tn = sum(1 for r in valid if r['model_safe'] and r['gt_safe'])
    fp = sum(1 for r in valid if not r['model_safe'] and r['gt_safe'])
    fn = sum(1 for r in valid if r['model_safe'] and not r['gt_safe'])

    acc = (tp + tn) / len(valid) if valid else 0

    both_unsafe = [r for r in valid if not r['model_safe'] and not r['gt_safe']]
    avg_gt_vul = None
    mae = None
    if both_unsafe:
        exact = sum(1 for r in both_unsafe if r['model_count'] == r['gt_count'])
        avg_gt_vul = exact / len(both_unsafe)
        mae = sum(abs(r['model_count'] - r['gt_count']) for r in both_unsafe) / len(both_unsafe)

    return {'acc': acc, 'avg_gt_vul': avg_gt_vul, 'mae': mae, 'n': len(valid), 'n_unsafe': len(both_unsafe)}

# ===== Analyze all 3 dimensions =====
dimensions = {
    'LOC': {
        'bins': ["≤20", "21-60", "61-120", ">120"],
        'key': 'loc_bin'
    },
    'Resources': {
        'bins': ["1", "2-3", "4-7", ">7"],
        'key': 'res_bin'
    },
    'Difficulty': {
        'bins': ["1", "2", "3", "4", "5", "6"],
        'key': 'diff_bin'
    }
}

all_results = {}

for dim_name, dim_info in dimensions.items():
    print(f"\n{'='*80}")
    print(f"  Dimension: {dim_name}")
    print(f"{'='*80}")

    bin_key = dim_info['key']

    # Print header
    header = f"{'Model':25s}"
    for b in dim_info['bins']:
        header += f" & {b:10s}"
    header += " & Overall"
    print(header)
    print("-" * len(header))

    dim_results = {}

    # For each model
    for model_name in sorted(model_results.keys()):
        results_by_bin = {b: [] for b in dim_info['bins']}
        all_for_model = []

        per_sample = model_results[model_name]
        for sid in sorted(per_sample.keys(), key=lambda x: int(x)):
            if sid not in sample_meta:
                continue
            r = per_sample[sid]
            bin_val = sample_meta[sid][bin_key]
            r = per_sample[sid]
            results_by_bin[bin_val].append(r)
            all_for_model.append(r)

        row = f"{model_name:25s}"
        for b in dim_info['bins']:
            m = compute_metrics(results_by_bin[b])
            if m:
                row += f" & {m['acc']:.2%}/{m['avg_gt_vul']:.2%}/{m['mae']:.2f}"
            else:
                row += " & --/--/--"

        overall = compute_metrics(all_for_model)
        if overall:
            row += f" & {overall['acc']:.2%}/{overall['avg_gt_vul']:.2%}/{overall['mae']:.2f}"

        print(row)

        # Save detailed results
        dim_results[model_name] = {
            b: compute_metrics(results_by_bin[b]) for b in dim_info['bins']
        }
        dim_results[model_name]['overall'] = overall

    all_results[dim_name] = dim_results

    # Print per-bin sample counts
    counts = {b: 0 for b in dim_info['bins']}
    for sid, meta in sample_meta.items():
        counts[meta[bin_key]] = counts.get(meta[bin_key], 0) + 1
    print(f"\nSample counts: {counts}")
    print(f"Total: {sum(counts.values())}")

print("\n\nDone!")
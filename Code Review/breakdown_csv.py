#!/usr/bin/env python3
"""
Break down iac_eval by 3 dimensions (LOC, Resources, Difficulty).
Export per-bin Acc / AvgGT-Vul / MAE to CSV files.
"""
import json, re, os, glob, csv

BASE_DIR = "/home/LLM for IaC/data/iac_eval"
GT_PATH = os.path.join(BASE_DIR, "tfsec_results.json")

with open(GT_PATH) as f:
    gt_data = json.load(f)
samples = gt_data['samples']

def loc_bin(loc):
    if loc <= 20:   return "<=20"
    if loc <= 60:   return "21-60"
    if loc <= 120:  return "61-120"
    return ">120"

def res_bin(n):
    if n == 1: return "1"
    if n <= 3: return "2-3"
    if n <= 7: return "4-7"
    return ">7"

def diff_bin(d):
    return str(d)

# Per-sample metadata
sample_meta = {}
for s in samples:
    idx = s['index']
    code = s['code']
    loc = code.count('\n') + 1
    n_resources = len(re.findall(r'resource\s+"([^"]+)"\s+"([^"]+)"\s*\{', code))
    if n_resources == 0:
        n_resources = 1
    sample_meta[str(idx)] = {
        'loc': loc, 'loc_bin': loc_bin(loc),
        'n_res': n_resources, 'res_bin': res_bin(n_resources),
        'difficulty': s['difficulty'], 'diff_bin': diff_bin(s['difficulty']),
    }

# Load model results
model_results = {}
for json_path in sorted(glob.glob(os.path.join(BASE_DIR, "*_eval_results.json"))):
    model_name = os.path.basename(json_path).replace("_eval_results.json", "")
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
        'DeepSeek-V3': 'DeepSeek-V3',
        'GPT-4_1-Mini': 'GPT-4.1-Mini',
        'GPT-4o': 'GPT-4o',
        'Gemini-2_5-Flash': 'Gemini-2.5-Flash',
        'Gemini-2_5-Pro': 'Gemini-2.5-Pro',
        'Gemini-2_0-Flash': 'Gemini-2.0-Flash',
        'Kimi-K2-Instruct': 'Kimi-K2-Instruct',
        'Kimi-K2_6': 'Kimi-K2.6',
        'Qwen3_5-122B-A10B': 'Qwen3.5-122B-A10B',
        'Step-3_5-Flash': 'Step-3.5-Flash',
        'Qwen3_5-397B-A17B': 'Qwen3.5-397B-A17B',
    }
    display = name_map.get(model_name, model_name)
    with open(json_path) as f:
        data = json.load(f)
    model_results[display] = data.get('per_sample_results', {})

def compute_metrics(results_subset):
    if not results_subset:
        return None
    valid = [r for r in results_subset if r.get('model_safe') is not None]
    if not valid:
        return None
    tp = sum(1 for r in valid if not r['model_safe'] and not r['gt_safe'])
    tn = sum(1 for r in valid if r['model_safe'] and r['gt_safe'])
    fp = sum(1 for r in valid if not r['model_safe'] and r['gt_safe'])
    fn = sum(1 for r in valid if r['model_safe'] and not r['gt_safe'])
    acc = (tp + tn) / len(valid)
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
    'LOC': {'bins': ["<=20", "21-60", "61-120", ">120"], 'key': 'loc_bin'},
    'Resources': {'bins': ["1", "2-3", "4-7", ">7"], 'key': 'res_bin'},
    'Difficulty': {'bins': ["1", "2", "3", "4", "5", "6"], 'key': 'diff_bin'},
}

for dim_name, dim_info in dimensions.items():
    bins = dim_info['bins']
    bin_key = dim_info['key']

    # Build output CSV
    csv_path = os.path.join(BASE_DIR, f"breakdown_{dim_name.lower()}.csv")
    fieldnames = ['Model', 'Bin', 'N', 'Acc', 'AvgGT-Vul', 'MAE', 'N_Unsafe']
    rows = []

    for model_name in sorted(model_results.keys()):
        per_sample = model_results[model_name]

        # Overall
        all_for_model = []
        for sid in sorted(per_sample.keys(), key=lambda x: int(x)):
            if sid in sample_meta:
                all_for_model.append(per_sample[sid])
        overall = compute_metrics(all_for_model)
        if overall:
            rows.append({
                'Model': model_name, 'Bin': 'Overall', 'N': overall['n'],
                'Acc': f"{overall['acc']:.4f}",
                'AvgGT-Vul': f"{overall['avg_gt_vul']:.4f}" if overall['avg_gt_vul'] is not None else '',
                'MAE': f"{overall['mae']:.4f}" if overall['mae'] is not None else '',
                'N_Unsafe': overall['n_unsafe'],
            })

        # Per bin
        results_by_bin = {b: [] for b in bins}
        for sid in sorted(per_sample.keys(), key=lambda x: int(x)):
            if sid not in sample_meta:
                continue
            r = per_sample[sid]
            bin_val = sample_meta[sid][bin_key]
            results_by_bin[bin_val].append(r)

        for b in bins:
            m = compute_metrics(results_by_bin[b])
            if m:
                rows.append({
                    'Model': model_name, 'Bin': b, 'N': m['n'],
                    'Acc': f"{m['acc']:.4f}",
                    'AvgGT-Vul': f"{m['avg_gt_vul']:.4f}" if m['avg_gt_vul'] is not None else '',
                    'MAE': f"{m['mae']:.4f}" if m['mae'] is not None else '',
                    'N_Unsafe': m['n_unsafe'],
                })

    # Write CSV
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  Wrote {csv_path}  ({len(rows)} rows)")

    # Print Overall summary for ALL models
    overall_rows = [r for r in rows if r['Bin'] == 'Overall']
    print(f"\n  {dim_name} — Overall:")
    print(f"  {'Model':30s} {'Acc':>8s} {'AvgGT-Vul':>10s} {'MAE':>8s} {'N':>5s}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*5}")
    for row in overall_rows:
        print(f"  {row['Model']:30s} {row['Acc']:>8s} {row['AvgGT-Vul']:>8s} {row['MAE']:>8s} {str(row['N']):>5s}")

    # Per-bin detail table
    print(f"\n  Per-bin detail ({dim_name}):")
    header = f"{'Model':25s}"
    for b in bins:
        header += f" & {b:10s}"
    header += f" & {'Overall':10s}"
    print(f"  {header}")
    print(f"  {'-'*120}")
    for model_name in sorted(model_results.keys()):
        model_rows = [r for r in rows if r['Model'] == model_name]
        if not model_rows:
            continue
        line = f"  {model_name:25s}"
        for b in bins:
            mr = [r for r in model_rows if r['Bin'] == b]
            if mr:
                line += f" & {mr[0]['Acc']}/{mr[0]['AvgGT-Vul']}/{mr[0]['MAE']}"
            else:
                line += " & --/--/--"
        ov = [r for r in model_rows if r['Bin'] == 'Overall']
        if ov:
            line += f" & {ov[0]['Acc']}/{ov[0]['AvgGT-Vul']}/{ov[0]['MAE']}"
        print(line)

    # Sample counts
    counts = {b: 0 for b in bins}
    for sid, meta in sample_meta.items():
        counts[meta[bin_key]] = counts.get(meta[bin_key], 0) + 1
    print(f"\n  Sample counts: {dict(counts)}")
    print(f"  Total: {sum(counts.values())}")

print("\nDone!")

print("\nDone!")
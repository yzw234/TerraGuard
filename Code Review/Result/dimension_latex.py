#!/usr/bin/env python3
"""
Generate LaTeX table fragments for dimension breakdown analysis.
"""
import json, re, os, glob

BASE_DIR = "/home/LLM for IaC/data/iac_eval"
GT_PATH = os.path.join(BASE_DIR, "tfsec_results.json")

with open(GT_PATH) as f:
    gt_data = json.load(f)
samples = gt_data['samples']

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
    return str(d)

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

model_results = {}
for json_path in sorted(glob.glob(os.path.join(BASE_DIR, "*_eval_results.json"))):
    model_name = os.path.basename(json_path).replace("_eval_results.json", "")
    name_map = {
        'gpt51': 'GPT-5.1', 'qwen2_5-7b-instruct': 'Qwen2.5-7B',
        'qwen2_5-14b-instruct': 'Qwen2.5-14B', 'qwen2_5-32b-instruct': 'Qwen2.5-32B',
        'qwen2_5-72b-instruct': 'Qwen2.5-72B', 'qwen-max': 'Qwen-Max',
        'DeepSeek-V4-Flash': 'DeepSeek-V4-Flash', 'DeepSeek-V3_2': 'DeepSeek-V3.2',
        'DeepSeek-V3': 'DeepSeek-V3', 'GLM-4_5-Air': 'GLM-4.5-Air',
        'Claude-Opus-4_6': 'Claude-Opus-4.6', 'Claude-Sonnet-4': 'Claude-Sonnet-4',
        'MiMo-V2-Flash': 'MiMo-V2-Flash', 'Doubao-Seed-2_0-pro': 'Doubao-Seed-2.0-pro',
        'GPT-4_1-Mini': 'GPT-4.1-Mini', 'GPT-4o': 'GPT-4o',
        'Gemini-2_5-Flash': 'Gemini-2.5-Flash', 'Gemini-2_5-Pro': 'Gemini-2.5-Pro',
        'Gemini-2_0-Flash': 'Gemini-2.0-Flash', 'Kimi-K2-Instruct': 'Kimi-K2-Instruct',
        'Kimi-K2_6': 'Kimi-K2.6', 'Qwen3_5-122B-A10B': 'Qwen3.5-122B-A10B',
        'Step-3_5-Flash': 'Step-3.5-Flash', 'Qwen3_5-397B-A17B': 'Qwen3.5-397B-A17B',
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
    acc = (tp + tn) / len(valid)
    both_unsafe = [r for r in valid if not r['model_safe'] and not r['gt_safe']]
    avg_gt_vul = None
    mae = None
    if both_unsafe:
        exact = sum(1 for r in both_unsafe if r['model_count'] == r['gt_count'])
        avg_gt_vul = exact / len(both_unsafe)
        mae = sum(abs(r['model_count'] - r['gt_count']) for r in both_unsafe) / len(both_unsafe)
    return {'acc': acc, 'avg_gt_vul': avg_gt_vul, 'mae': mae, 'n': len(valid), 'n_unsafe': len(both_unsafe)}

dimensions = {
    'LOC': {'bins': ["≤20", "21-60", "61-120", ">120"], 'key': 'loc_bin', 'label': 'LOC Bins'},
    'Resources': {'bins': ["1", "2-3", "4-7", ">7"], 'key': 'res_bin', 'label': 'Resources Bins'},
    'Difficulty': {'bins': ["1", "2", "3", "4", "5", "6"], 'key': 'diff_bin', 'label': 'Difficulty Bins'},
}

model_order = [
    'GPT-5.1', 'GPT-4.1-Mini', 'Claude-Sonnet-4', 'Claude-Opus-4.6',
    'MiMo-V2-Flash', 'Doubao-Seed-2.0-pro', 'Kimi-K2-Instruct', 'Kimi-K2.6',
    'Step-3.5-Flash', 'Qwen3.5-122B-A10B', 'GLM-4.5-Air', 'Qwen-Max',
    'Gemini-2.5-Flash', 'Gemini-2.5-Pro',
    'DeepSeek-V3.2', 'DeepSeek-V3', 'DeepSeek-V4-Flash',
    'Qwen3.5-397B-A17B', 'Qwen2.5-72B', 'Qwen2.5-32B', 'Qwen2.5-14B', 'Qwen2.5-7B',
]

for dim_name, dim_info in dimensions.items():
    bins = dim_info['bins']
    bin_key = dim_info['key']

    all_metrics = {}
    for model_name in sorted(model_results.keys()):
        results_by_bin = {b: [] for b in bins}
        per_sample = model_results[model_name]
        for sid in sorted(per_sample.keys(), key=lambda x: int(x)):
            if sid not in sample_meta:
                continue
            r = per_sample[sid]
            bin_val = sample_meta[sid][bin_key]
            results_by_bin[bin_val].append(r)
        all_metrics[model_name] = {b: compute_metrics(results_by_bin[b]) for b in bins}

    overall_metrics_all = {}
    for model_name in sorted(model_results.keys()):
        all_for_model = []
        per_sample = model_results[model_name]
        for sid in sorted(per_sample.keys(), key=lambda x: int(x)):
            if sid in sample_meta:
                all_for_model.append(per_sample[sid])
        overall_metrics_all[model_name] = compute_metrics(all_for_model)

    # Per-bin rankings
    best_acc, second_acc = {}, {}
    best_vul, second_vul = {}, {}
    best_mae, second_mae = {}, {}

    for b in bins:
        accs = [(m, all_metrics[m][b]['acc']) for m in all_metrics if all_metrics[m][b] and all_metrics[m][b]['acc'] is not None]
        accs.sort(key=lambda x: -x[1])
        if accs:
            best_acc[b] = accs[0][0]
            second_acc[b] = accs[1][0] if len(accs) > 1 else None

        vuls = [(m, all_metrics[m][b]['avg_gt_vul']) for m in all_metrics if all_metrics[m][b] and all_metrics[m][b]['avg_gt_vul'] is not None]
        vuls.sort(key=lambda x: -x[1])
        if vuls:
            best_vul[b] = vuls[0][0]
            second_vul[b] = vuls[1][0] if len(vuls) > 1 else None

        maes = [(m, all_metrics[m][b]['mae']) for m in all_metrics if all_metrics[m][b] and all_metrics[m][b]['mae'] is not None]
        maes.sort(key=lambda x: x[1])
        if maes:
            best_mae[b] = maes[0][0]
            second_mae[b] = maes[1][0] if len(maes) > 1 else None

    # Overall rankings
    def rank_overall(metric_key, reverse=True):
        items = [(m, overall_metrics_all[m][metric_key]) for m in overall_metrics_all
                 if overall_metrics_all[m] and overall_metrics_all[m][metric_key] is not None]
        if not items:
            return None, None
        items.sort(key=lambda x: -x[1] if reverse else x[1])
        return items[0][0], (items[1][0] if len(items) > 1 else None)

    best_acc_ov, second_acc_ov = rank_overall('acc', True)
    best_vul_ov, second_vul_ov = rank_overall('avg_gt_vul', True)
    best_mae_ov, second_mae_ov = rank_overall('mae', False)

    # Sample counts
    bin_counts = {b: 0 for b in bins}
    for sid, meta in sample_meta.items():
        bin_counts[meta[bin_key]] = bin_counts.get(meta[bin_key], 0) + 1

    total_cols = 1 + len(bins) * 3 + 3

    def cell(val, metric_tag, bin_val, model_name):
        if val is None:
            return "--"
        if bin_val == 'overall':
            if metric_tag == 'acc':
                best, second = best_acc_ov, second_acc_ov
            elif metric_tag == 'avg_gt_vul':
                best, second = best_vul_ov, second_vul_ov
            else:
                best, second = best_mae_ov, second_mae_ov
        else:
            if metric_tag == 'acc':
                best, second = best_acc.get(bin_val), second_acc.get(bin_val)
            elif metric_tag == 'avg_gt_vul':
                best, second = best_vul.get(bin_val), second_vul.get(bin_val)
            else:
                best, second = best_mae.get(bin_val), second_mae.get(bin_val)

        if isinstance(val, float):
            s = f"{val:.2%}" if metric_tag != 'mae' else f"{val:.2f}"
        else:
            s = str(val)

        if model_name == best:
            return f"\\cellcolor{{SOTAPurple}}\\textbf{{{s}}}"
        elif model_name == second:
            return f"\\cellcolor{{SecondGold}}\\textbf{{{s}}}"
        return s

    print(f"\n% ===== Dimension: {dim_name} =====")
    print(f"% Sample counts: {dict(bin_counts)}")
    print(r"\begin{table*}[t]\centering")
    print(r"\begingroup\footnotesize")
    print(r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{0.9}")

    col_spec = "l" + " >{\\centering\\arraybackslash}X" * (len(bins) * 3 + 3)
    print(f"\\begin{{tabularx}}{{\\textwidth}}{{{col_spec}}}")
    print(r"\toprule")

    span_bins = len(bins) * 3
    print(f"\\textbf{{Model}} & \\multicolumn{{{span_bins}}}{{c}}{{\\textbf{{{dim_info['label']}}}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{Overall}}}} \\\\")
    print(f"\\cmidrule(lr){{2-{1+span_bins}}} \\cmidrule(lr){{{2+span_bins}-{total_cols}}}")

    sub = ""
    for b in bins:
        sub += f" & \\textbf{{Acc}} & \\textbf{{AvgVul}} & \\textbf{{MAE}}"
    sub += " & \\textbf{Acc} & \\textbf{AvgVul} & \\textbf{MAE} \\\\"
    print(sub)
    print(r"\midrule")

    for mn in model_order:
        if mn not in all_metrics:
            continue
        row = mn
        for b in bins:
            m = all_metrics[mn][b]
            if m:
                row += f" & {cell(m['acc'], 'acc', b, mn)} & {cell(m['avg_gt_vul'], 'avg_gt_vul', b, mn)} & {cell(m['mae'], 'mae', b, mn)}"
            else:
                row += " & -- & -- & --"
        ov = overall_metrics_all[mn]
        if ov:
            row += f" & {cell(ov['acc'], 'acc', 'overall', mn)} & {cell(ov['avg_gt_vul'], 'avg_gt_vul', 'overall', mn)} & {cell(ov['mae'], 'mae', 'overall', mn)}"
        print(row + r" \\")

    # N row
    row = "\\textbf{N}"
    for b in bins:
        row += f" & \\multicolumn{{3}}{{c}}{{{bin_counts[b]}}}"
    row += f" & \\multicolumn{{3}}{{c}}{{{sum(bin_counts.values())}}} \\\\"
    print(row)

    print(r"\bottomrule\end{tabularx}")
    print(r"\endgroup")
    print(r"\caption{Code Review Performance Breakdown by " + dim_name + r"}")
    print(r"\label{tab:breakdown_" + dim_name.lower() + r"}")
    print(r"\end{table*}")

# Usage (repo root, PYTHONPATH=.): python tools/present/qwen_zeroshot_salvage.py <dir holding answers.jsonl>  -> <dir>/metrics.json
# Sensitivity check: for answers cut at the token limit, keep the complete objects written before the cut (exact duplicates removed).
import sys, re, json, types
sys.path.insert(0, "tools/present"); import qwen_zeroshot_geom as Q
orig = Q.parse
def salv(text):
    p = orig(text)
    if p is not None: return p
    objs = list(dict.fromkeys(re.findall(r"\{[^{}]*\}", text)))
    return orig("[" + ",".join(objs) + "]") if objs else None
Q.parse = salv
a = types.SimpleNamespace(out=sys.argv[1], cache="data/nuscenes/laq_cache_v4hs2", tau_dir="results/teacher_v4hs2/tau", model_name="Qwen3.5-397B-A17B-FP8 zero-shot, truncated answers salvaged")
Q.evaluate(a)

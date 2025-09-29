import wandb
import pandas as pd
import math
from collections import defaultdict
from datetime import datetime, timezone, timedelta

# --- CONFIG ---
ENTITY = "dchopard"
PROJECT = "NDS"
LR_FILTER = 0.001
INIT_TEMP_FILTER = 10
DATE_FROM = datetime(2025, 8, 29, 0, 0, 0) 
DATE_TO   = datetime(2025, 9, 15, 23, 59, 59)  
TARGET_EPOCH = 999

METRICS = [
    "val/f1score_cell_types_25",
    "val/accuracy_cell_types_25",
    "val/auroc_cell_types_25",
    "val/auprc_cell_types_25",
    "val/f1score_cell_types_50",
    "val/accuracy_cell_types_50",
    "val/auroc_cell_types_50",
    "val/auprc_cell_types_50",
    "val/f1score_cell_types_98",
    "val/accuracy_cell_types_98",
    "val/auroc_cell_types_98",
    "val/auprc_cell_types_98",
]
# -------------

api = wandb.Api()

def epoch_from_row(row):
    if "epoch" in row and row["epoch"] is not None:
        try:
            return int(row["epoch"])
        except Exception:
            pass
    return row.get("_step")

def collect_run_history(run, metrics):
    """Return {epoch: {metric: value}} for this run."""
    data = defaultdict(dict)
    for row in run.scan_history(keys=["epoch", "_step"] + metrics):
        ep = epoch_from_row(row)
        if ep is None:
            continue
        for m in metrics:
            val = row.get(m)
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                data[ep][m] = val
    return dict(data)

# --- filter runs by config and creation time ---
runs = api.runs(f"{ENTITY}/{PROJECT}")

filtered = []
for run in runs:
    cfg = dict(run.config or {})
    model_cfg = cfg.get("model", {})
    lr = model_cfg.get("lr")
    init_temp = model_cfg.get("init_temp")
    num_k = model_cfg.get("num_k")
    seed = cfg.get("seed")

    created_at = run.created_at
    created_at = datetime.strptime(created_at, "%Y-%m-%dT%H:%M:%SZ")

    if lr == LR_FILTER and init_temp == INIT_TEMP_FILTER and DATE_FROM <= created_at <= DATE_TO:
        hist = collect_run_history(run, METRICS)
        filtered.append({
            "num_k": num_k,
            "seed": seed,
            "created_at": created_at,
            "history": hist,
            "run_id": run.id,
            "run_name": run.name,
        })

# --- group by num_k ---
by_k = defaultdict(list)
for r in filtered:
    by_k[r["num_k"]].append(r)

def mean_std(values):
    if not values:
        return (None, None, 0)
    n = len(values)
    mean = sum(values) / n
    if n == 1:
        return (mean, 0.0, n)
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return (mean, var ** 0.5, n)

# --- aggregate ---
rows_epoch1000 = []
rows_best = []

for num_k, runs_k in sorted(by_k.items(), key=lambda x: x[0] if x[0] is not None else -1):
    # ---------- metrics at TARGET_EPOCH ----------
    vals_at_target = {m: [] for m in METRICS}
    for r in runs_k:
        hist = r["history"]
        if TARGET_EPOCH in hist:
            for m in METRICS:
                if m in hist[TARGET_EPOCH]:
                    vals_at_target[m].append(hist[TARGET_EPOCH][m])

    agg_1000 = {}
    for m in METRICS:
        mean, std, n = mean_std(vals_at_target[m])
        agg_1000[f"{m}_mean"] = mean
        agg_1000[f"{m}_std"] = std
        agg_1000[f"{m}_n"] = n

    rows_epoch1000.append({
        "num_k": num_k,
        **agg_1000
    })

    # ---------- best epoch by mean F1 across seeds ----------
    # 1) gather all epochs present in at least one seed
    epochs = set()
    for r in runs_k:
        epochs.update(r["history"].keys())
    if not epochs:
        continue

    # 2) compute mean F1 at each epoch across available seeds
    mean_f1_by_epoch = {}
    per_epoch_metric_values = {}  # epoch -> metric -> list of values (for computing mean/std later)
    for ep in epochs:
        f1_vals = []
        metric_vals = {m: [] for m in METRICS}
        for r in runs_k:
            hist = r["history"]
            if ep in hist:
                for m in METRICS:
                    if m in hist[ep]:
                        metric_vals[m].append(hist[ep][m])
                if "val/f1score_cell_types_25" in hist[ep]:
                    f1_vals.append(hist[ep]["val/f1score_cell_types_25"])
        if metric_vals:  # any values at this epoch
            per_epoch_metric_values[ep] = metric_vals
        mean_f1_by_epoch[ep] = sum(f1_vals) / len(f1_vals) if f1_vals else None

    # 3) choose epoch maximizing mean F1 (ignore epochs with None)
    valid_epochs = [ep for ep, mf1 in mean_f1_by_epoch.items() if (mf1 is not None and ep >= 50 and ep < 1000)]
    if not valid_epochs:
        continue
    best_epoch = max(valid_epochs, key=lambda ep: mean_f1_by_epoch[ep])

    # 4) compute mean/std/count for all metrics at best_epoch
    agg_best = {}
    for m in METRICS:
        vals = per_epoch_metric_values.get(best_epoch, {}).get(m, [])
        mean, std, n = mean_std(vals)
        agg_best[f"{m}_mean"] = mean
        agg_best[f"{m}_std"] = std
        agg_best[f"{m}_n"] = n

    rows_best.append({
        "num_k": num_k,
        "best_epoch": best_epoch,
        **agg_best
    })

# --- as DataFrames ---
df_epoch1000 = pd.DataFrame(rows_epoch1000).sort_values("num_k")
df_best = pd.DataFrame(rows_best).sort_values("num_k")

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", None)

print("\n=== Metrics at epoch 1000 (lr=0.001, init_temp=10, created: 2025-08-29 .. 2025-09-15) ===")
if df_epoch1000.empty:
    print("No data found at epoch 1000 for the filtered runs.")
else:
    print(df_epoch1000.to_string(index=False, float_format=lambda x: f"{x:.6f}" if isinstance(x, float) else str(x)))

print("\n=== Best epoch by mean F1 across seeds, with metrics at that epoch ===")
if df_best.empty:
    print("No best-epoch data found for the filtered runs.")
else:
    print(df_best.to_string(index=False, float_format=lambda x: f"{x:.6f}" if isinstance(x, float) else str(x)))

# (Optional) save CSVs
df_epoch1000.to_csv("epoch1000_metrics_by_num_k.csv", index=False)
df_best.to_csv("best_epoch_metrics_by_num_k.csv", index=False)

#!/usr/bin/env python3
"""
Creative Forecast — Final (Interactive + CLI)

Scores ad creatives (video + static) from an Excel workbook and recommends
Keep & Scale, Rotate, or Pause per community. Supports a rolling N-month
window with optional time-decay, low-data guardrails, and a growing master file.

USAGE (CLI examples):

  # Non-interactive: provide arguments
  python creative_forecast.py \
    --input "Creative Forecast Sample Community Data.xlsx" \
    --output Creative_Forecast_Recommendations.xlsx \
    --months 6 --decay 0.9

  # Append a new month into a growing master, then evaluate the master
  python creative_forecast.py \
    --input "Creative Forecast Sample Community Data.xlsx" \
    --update_master Creative_Forecast_Master.xlsx \
    --evaluate_master \
    --output Creative_Forecast_Recommendations.xlsx \
    --months 6 --decay 0.9

  # Interactive: omit --input or pass --prompt to be asked for file names and options
  python creative_forecast.py --prompt
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------- CONFIG ----------------------
WEIGHTS = {
    "video":   {"leads": 0.50, "cpl": 0.20, "lp_views": 0.10, "link_clicks": 0.05, "video_p75": 0.10, "avg_watch_time": 0.05},
    "static":  {"leads": 0.60, "cpl": 0.20, "lp_views": 0.15, "ctr": 0.05},
}
TOP_TIER_PCT    = 0.20  # top 20% -> Keep & Scale
BOTTOM_TIER_PCT = 0.20  # bottom 20% -> Pause
SHIFT_PCT       = 0.15  # suggest moving 15% of spend from Pause to Keep & Scale

DATA_SHEET_NAME = "Data"

# ---------------------- HELPERS ----------------------
def zscore(series: pd.Series) -> pd.Series:
    """Return z-scores; if std=0, return zeros to avoid NaNs."""
    s = series.astype(float)
    std = s.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std

def _base_data_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep canonical Data-sheet columns, normalize Month to YYYY-MM."""
    cols = ["Community","Month","Creative","Creative_Type","Spend","Budget_Month",
            "Impressions","Leads","LP_Views","Link_Clicks","Video_P75","Avg_Watch_Time"]
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            out[c] = np.nan
    # Normalize Month
    out["Month"] = pd.to_datetime(out["Month"], errors="coerce").dt.to_period("M").astype(str)
    return out[cols]

def _normalize_month_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Add Month_Start (timestamp) and Month_Period (period) columns."""
    m_str = df["Month"].astype(str)
    # ensure parseable YYYY-MM-dd by adding -01 where missing
    m_norm = m_str.where(m_str.str.match(r"^\d{4}-\d{2}$") == False, m_str + "-01")
    month_dt = pd.to_datetime(m_norm, errors="coerce")
    month_dt = month_dt.fillna(pd.to_datetime(df["Month"], errors="coerce"))
    if month_dt.isna().all():
        raise ValueError("Could not parse Month values; expected YYYY-MM or a valid date")
    df = df.copy()
    df["Month_Start"]  = month_dt.dt.to_period("M").dt.to_timestamp()
    df["Month_Period"] = df["Month_Start"].dt.to_period("M")
    return df

def load_data(path: str | Path) -> pd.DataFrame:
    """Read Excel Data sheet, coerce types, and normalize Month fields."""
    df = pd.read_excel(path, sheet_name=DATA_SHEET_NAME)
    # coerce numeric
    num_cols = ["Spend","Budget_Month","Impressions","Leads","LP_Views","Link_Clicks","Video_P75","Avg_Watch_Time"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # fill counts with 0; leave Avg_Watch_Time as-is
    for c in ["Spend","Budget_Month","Impressions","Leads","LP_Views","Link_Clicks","Video_P75"]:
        if c in df.columns:
            df[c] = df[c].fillna(0)
    # required columns
    required = ["Community","Month","Creative","Creative_Type","Spend","Budget_Month",
                "Impressions","Leads","LP_Views","Link_Clicks"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    # normalize
    df = _normalize_month_fields(df)
    return df

def filter_and_weight_window(df: pd.DataFrame, months: int, asof: str | None, decay: float) -> pd.DataFrame:
    """Subset to rolling window and apply time-decay weights."""
    if asof is not None:
        try:
            asof_ts = pd.to_datetime(asof + "-01")
        except Exception:
            asof_ts = pd.to_datetime(asof, errors="coerce")
        if pd.isna(asof_ts):
            raise ValueError(f"Invalid --asof value: {asof}")
    else:
        asof_ts = df["Month_Start"].max()

    asof_period  = asof_ts.to_period("M")
    start_period = asof_period - (months - 1)
    mask = (df["Month_Period"] >= start_period) & (df["Month_Period"] <= asof_period)
    dfw = df.loc[mask].copy()

    # time-decay weights
    if decay <= 0 or decay > 1:
        decay = 1.0
    asof_idx  = asof_ts.year * 12 + asof_ts.month
    month_idx = dfw["Month_Start"].dt.year * 12 + dfw["Month_Start"].dt.month
    dfw["_months_back"] = (asof_idx - month_idx).astype(int)
    dfw["_time_w"]      = (decay ** dfw["_months_back"]).astype(float)

    # weighted sums
    for c in ["Leads","LP_Views","Link_Clicks","Impressions","Video_P75","Spend","Budget_Month"]:
        if c in dfw.columns:
            dfw[c + "_W"] = dfw[c].fillna(0) * dfw["_time_w"]

    # weighted average watch time by impressions * time_w
    if "Avg_Watch_Time" in dfw.columns:
        tmp = dfw.copy()
        tmp["_den"] = tmp["Impressions"].fillna(0) * tmp["_time_w"]
        awt = (tmp.groupby(["Community","Creative","Creative_Type"])
                 .apply(lambda g: (g["Avg_Watch_Time"].fillna(0) * g["_den"]).sum() / (g["_den"].sum() if g["_den"].sum() != 0 else np.nan))
                 .rename("Avg_Watch_Time")
               ).reset_index()
    else:
        awt = pd.DataFrame(columns=["Community","Creative","Creative_Type","Avg_Watch_Time"])

    # active months
    active_months = (dfw.groupby(["Community","Creative","Creative_Type"])["Month_Period"]
                       .nunique().rename("Active_Months")).reset_index()

    # aggregate weighted sums
    agg = (dfw.groupby(["Community","Creative","Creative_Type"], dropna=False)
             .agg({
                 "Leads_W":"sum","LP_Views_W":"sum","Link_Clicks_W":"sum",
                 "Impressions_W":"sum","Video_P75_W":"sum","Spend_W":"sum","Budget_Month_W":"sum"
             })
             .reset_index())

    # rename back to base names
    agg = agg.rename(columns={
        "Leads_W":"Leads","LP_Views_W":"LP_Views","Link_Clicks_W":"Link_Clicks",
        "Impressions_W":"Impressions","Video_P75_W":"Video_P75",
        "Spend_W":"Spend","Budget_Month_W":"Budget_Month"
    })

    # merge weighted AWT + active months
    agg = agg.merge(awt, on=["Community","Creative","Creative_Type"], how="left")
    agg = agg.merge(active_months, on=["Community","Creative","Creative_Type"], how="left")

    # window metadata
    agg["Window_Start"] = start_period.start_time
    agg["Window_End"]   = asof_period.start_time
    agg["Decay"]        = decay

    return agg

def score_and_recommend(agg: pd.DataFrame, min_months: int, min_impressions: int) -> pd.DataFrame:
    """Compute metrics, scores, tiers, and suggested spend shifts within each community."""
    out = agg.copy()

    # derived metrics
    out["CPL"] = out["Spend"] / out["Leads"].replace(0, np.nan)
    out["CTR"] = out["Link_Clicks"] / out["Impressions"].replace(0, np.nan)

    # community totals for efficiency
    comm_totals = (out.groupby("Community")
                     .agg({"Leads":"sum","Spend":"sum"})
                     .rename(columns={"Leads":"_LeadsTot","Spend":"_SpendTot"})
                     .reset_index())
    out = out.merge(comm_totals, on="Community", how="left")
    out["Lead_Share"]  = out["Leads"] / out["_LeadsTot"].replace(0, np.nan)
    out["Spend_Share"] = out["Spend"] / out["_SpendTot"].replace(0, np.nan)
    out["Efficiency"]  = out["Lead_Share"] - out["Spend_Share"]

    # low data flags
    out["Active_Months"]  = out["Active_Months"].fillna(0).astype(int)
    out["Low_Data"]       = (out["Active_Months"] < int(min_months)) | (out["Impressions"].fillna(0) < int(min_impressions))

    # z-scores within community
    for col in ["Leads","CPL","LP_Views","Link_Clicks","Video_P75","Avg_Watch_Time","CTR"]:
        zname = f"z_{col}"
        out[zname] = out.groupby("Community", group_keys=False)[col].apply(lambda s: zscore(s.fillna(0)))

    # final score (type-specific)
    def row_score(r):
        if str(r["Creative_Type"]).lower() == "video":
            w = WEIGHTS["video"]
            return (w["leads"]*r["z_Leads"] + w["cpl"]*(-r["z_CPL"]) + w["lp_views"]*r["z_LP_Views"]
                    + w["link_clicks"]*r["z_Link_Clicks"] + w["video_p75"]*r["z_Video_P75"]
                    + w["avg_watch_time"]*r["z_Avg_Watch_Time"])
        else:
            w = WEIGHTS["static"]
            return (w["leads"]*r["z_Leads"] + w["cpl"]*(-r["z_CPL"]) + w["lp_views"]*r["z_LP_Views"]
                    + w["ctr"]*r["z_CTR"])

    out["Score"] = out.apply(row_score, axis=1)
    out["Rank"]  = out.groupby("Community")["Score"].rank(ascending=False, method="dense")

    # tiers per community
    def tier_labels(g: pd.DataFrame) -> pd.Series:
        n = len(g)
        top_k = max(1, int(np.ceil(n * TOP_TIER_PCT)))
        bot_k = max(1, int(np.ceil(n * BOTTOM_TIER_PCT)))
        srt = g.sort_values("Score", ascending=False)
        labels = pd.Series(index=g.index, dtype="object")
        labels.loc[srt.index[:top_k]]  = "Keep & Scale"
        labels.loc[srt.index[-bot_k:]] = "Pause"
        labels.loc[labels.isna()]      = "Rotate"
        return labels

    out["Recommendation"] = out.groupby("Community", group_keys=False).apply(tier_labels)
    # override to Rotate if low data
    out.loc[out["Low_Data"], "Recommendation"] = "Rotate"

    # suggested spend shifts: move SHIFT_PCT of total community spend from Pause -> Keep & Scale
    results = []
    for comm, g in out.groupby("Community"):
        total_spend  = g["Spend"].sum()
        shift_budget = total_spend * SHIFT_PCT

        top_mask = g["Recommendation"] == "Keep & Scale"
        bot_mask = g["Recommendation"] == "Pause"

        # distribute additions to top by positive score offset
        top_scores  = g.loc[top_mask, "Score"]
        top_weights = np.maximum(top_scores - top_scores.min(), 1e-6)
        top_weights = top_weights / top_weights.sum() if top_weights.sum() > 0 else np.ones(top_mask.sum())/max(1, top_mask.sum())

        # distribute reductions to bottom by current spend
        bot_spend   = g.loc[bot_mask, "Spend"]
        bot_weights = bot_spend / bot_spend.sum() if bot_spend.sum() > 0 else np.ones(bot_mask.sum())/max(1, bot_mask.sum())

        delta = pd.Series(0.0, index=g.index)
        if len(top_weights) > 0:
            delta.loc[top_mask] = shift_budget * top_weights.values
        if len(bot_weights) > 0:
            delta.loc[bot_mask] = -shift_budget * bot_weights.values

        h = g.copy()
        h["Delta_Spend"]    = delta
        h["Suggested_Spend"] = h["Spend"] + h["Delta_Spend"]
        results.append(h)

    out2 = pd.concat(results, ignore_index=True)

    # final columns
    cols = [
        "Community","Creative","Creative_Type",
        "Leads","Spend","CPL","LP_Views","Link_Clicks","Impressions",
        "Video_P75","Avg_Watch_Time","Lead_Share","Spend_Share","Efficiency",
        "Score","Rank","Recommendation","Suggested_Spend","Delta_Spend",
        "Active_Months","Low_Data","Window_Start","Window_End","Decay"
    ]
    cols = [c for c in cols if c in out2.columns]
    return out2[cols].sort_values(["Community","Score"], ascending=[True, False])

# ---------------------- MAIN ----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help=f"Path to input Excel (sheet '{DATA_SHEET_NAME}'). If omitted, you'll be prompted.")
    ap.add_argument("--output", default="Creative_Forecast_Recommendations.xlsx", help="Path to output Excel")
    ap.add_argument("--months", type=int, default=6, help="Number of most recent months to include (inclusive)")
    ap.add_argument("--asof", type=str, default=None, help="Anchor month YYYY-MM (default: max Month in data)")
    ap.add_argument("--decay", type=float, default=1.0, help="Recency factor in (0,1]; 1.0 = no decay")
    ap.add_argument("--min_months", type=int, default=2, help="Min distinct months active to avoid low data flag")
    ap.add_argument("--min_impressions", type=int, default=1000, help="Min impressions in window to avoid low data flag")
    ap.add_argument("--update_master", type=str, default=None, help="Path to a growing master Excel to update (sheet Data)")
    ap.add_argument("--evaluate_master", action="store_true", help="If set, score using the updated master instead of --input")
    ap.add_argument("--prompt", action="store_true", help="Force interactive prompts even if arguments are provided")
    args = ap.parse_args()

    # ---------- Interactive helpers ----------
    def _ask_path(prompt_text: str, default: str | None = None, must_exist: bool = True) -> Path:
        while True:
            raw = input(f"{prompt_text}" + (f" [{default}]" if default else "") + ": ").strip()
            if not raw and default:
                raw = default
            if not raw:
                print("Please enter a file name.")
                continue
            cand = Path(raw)
            # If no suffix, try .xlsx by default
            if cand.suffix == "":
                cand_x = cand.with_suffix(".xlsx")
                if cand_x.exists():
                    cand = cand_x
            if must_exist and not cand.exists():
                print(f"File not found: {cand}. Try again.")
                continue
            return cand

    def _ask_str(prompt_text: str, default: str | None = None) -> str:
        raw = input(f"{prompt_text}" + (f" [{default}]" if default else "") + ": ").strip()
        return raw or (default or "")

    def _ask_int(prompt_text: str, default: int) -> int:
        raw = input(f"{prompt_text} [{default}]: ").strip()
        if not raw:
            return default
        try:
            return int(raw)
        except Exception:
            print("Invalid integer. Using default.")
            return default

    def _ask_float(prompt_text: str, default: float) -> float:
        raw = input(f"{prompt_text} [{default}]: ").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except Exception:
            print("Invalid number. Using default.")
            return default

    def _ask_yesno(prompt_text: str, default_yes: bool = True) -> bool:
        default_hint = "Y/n" if default_yes else "y/N"
        raw = input(f"{prompt_text} [{default_hint}]: ").strip().lower()
        if not raw:
            return default_yes
        return raw in ("y","yes")

    # ---------- Interactive mode ----------
    if args.input is None or args.prompt:
        print("\nInteractive mode — fill in a few details (press Enter to accept defaults).")
        in_path = _ask_path("Enter Excel file name for input", default=args.input or "Creative Forecast Sample Community Data.xlsx", must_exist=True)
        out_path = _ask_str("Enter output file name", default=args.output)
        months = _ask_int("How many recent months to include", args.months)
        decay = _ask_float("Recency weight (1.0 = none, try 0.9)", args.decay)
        use_master = _ask_yesno("Append to a master workbook and optionally evaluate it", default_yes=False)
        if use_master:
            master_path = _ask_path("Path to master workbook (will be created if missing)", default="Creative_Forecast_Master.xlsx", must_exist=False)
            eval_master = _ask_yesno("After updating master, score using the master", default_yes=True)
            args.update_master = str(master_path)
            args.evaluate_master = bool(eval_master)
        # Apply interactive values
        args.input = str(in_path)
        args.output = out_path or args.output
        args.months = months
        args.decay = decay

    # load input
    df = load_data(args.input)

    # optional: update/evaluate master
    if args.update_master:
        master_path = Path(args.update_master)
        if master_path.exists():
            try:
                df_master = pd.read_excel(master_path, sheet_name=DATA_SHEET_NAME)
            except Exception:
                df_master = pd.DataFrame(columns=["Community","Month","Creative","Creative_Type","Spend","Budget_Month",
                                                  "Impressions","Leads","LP_Views","Link_Clicks","Video_P75","Avg_Watch_Time"])
        else:
            df_master = pd.DataFrame(columns=["Community","Month","Creative","Creative_Type","Spend","Budget_Month",
                                              "Impressions","Leads","LP_Views","Link_Clicks","Video_P75","Avg_Watch_Time"])

        df_new   = _base_data_columns(df)
        df_master= _base_data_columns(df_master)
        combined = pd.concat([df_master, df_new], ignore_index=True)

        key_cols = ["Community","Month","Creative","Creative_Type"]
        combined = combined.sort_index().drop_duplicates(subset=key_cols, keep="last")

        with pd.ExcelWriter(master_path, engine="openpyxl") as w:
            combined.to_excel(w, index=False, sheet_name=DATA_SHEET_NAME)

        print(f"Master updated at {master_path} with {len(df_new)} rows merged (total {len(combined)}).")

        if args.evaluate_master:
            # reload master via load_data() to ensure Month fields are normalized
            df = load_data(master_path)

    # window filter + decay
    dfw = filter_and_weight_window(df, months=args.months, asof=args.asof, decay=args.decay)

    # score + recommend
    summary = score_and_recommend(dfw, min_months=args.min_months, min_impressions=args.min_impressions)

    # write output
    with pd.ExcelWriter(args.output, engine="openpyxl") as w:
        summary.to_excel(w, index=False, sheet_name="Summary")
        for comm, g in summary.groupby("Community"):
            safe = str(comm)[:31]
            g.sort_values(["Recommendation","Score"], ascending=[True, False]).to_excel(w, index=False, sheet_name=safe)

    print(f"Creative Forecast wrote recommendations to {args.output}")

if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "train.csv"
SUBMISSION_PATH = ROOT / "submissions" / "santander_value_prediction_blend.csv"
AUDIT_PATH = ROOT / "reports" / "final_submission_audit.json"
DASHBOARD_PATH = ROOT / "dashboard.html"


MODEL_RESULTS = [
    {"model": "Fold-median baseline", "rmse": 1.756590, "stage": "Baseline"},
    {"model": "Extra Trees", "rmse": 1.507848, "stage": "Model search"},
    {"model": "XGBoost", "rmse": 1.479399, "stage": "Model search"},
    {"model": "Random Forest", "rmse": 1.456909, "stage": "Model search"},
    {"model": "LightGBM", "rmse": 1.448198, "stage": "Model search"},
    {"model": "LightGBM + KBest 500", "rmse": 1.435556, "stage": "Feature selection"},
    {"model": "LightGBM + row statistics", "rmse": 1.358070, "stage": "Feature engineering"},
    {"model": "Tuned LightGBM", "rmse": 1.343177, "stage": "Tuning"},
    {"model": "Final 89/11 blend", "rmse": 1.341614, "stage": "Ensemble"},
]


def histogram(values: np.ndarray, bins: int = 18) -> list[dict[str, float | int]]:
    counts, edges = np.histogram(values, bins=bins)
    return [
        {
            "start": float(edges[index]),
            "end": float(edges[index + 1]),
            "count": int(count),
        }
        for index, count in enumerate(counts)
    ]


def quantiles(values: np.ndarray) -> list[dict[str, float | str]]:
    return [
        {"label": label, "value": float(np.quantile(values, q))}
        for label, q in [
            ("Minimum", 0.00),
            ("P01", 0.01),
            ("P10", 0.10),
            ("Median", 0.50),
            ("P90", 0.90),
            ("P99", 0.99),
            ("Maximum", 1.00),
        ]
    ]


def build_payload() -> dict[str, object]:
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    submission = pd.read_csv(SUBMISSION_PATH, dtype={"ID": "string"})
    train = pd.read_csv(TRAIN_PATH, dtype={"ID": "string"})

    target = train["target"].to_numpy(dtype=float)
    log_target = np.log1p(target)
    feature_frame = train.drop(columns=["ID", "target"])
    feature_values = feature_frame.to_numpy(dtype=float, copy=False)
    nonzero_mask = feature_values != 0

    row_nonzero = nonzero_mask.sum(axis=1)
    row_zero_percent = (1 - row_nonzero / feature_values.shape[1]) * 100
    row_sum = feature_values.sum(axis=1)
    row_max = feature_values.max(axis=1)
    row_mean_nonzero = np.divide(
        row_sum,
        row_nonzero,
        out=np.zeros_like(row_sum, dtype=float),
        where=row_nonzero != 0,
    )

    feature_zero_percent = (1 - nonzero_mask.mean(axis=0)) * 100
    feature_unique = feature_frame.nunique(dropna=False).to_numpy()
    log_target_series = pd.Series(log_target, index=feature_frame.index)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlations = feature_frame.corrwith(log_target_series).replace(
            [np.inf, -np.inf], np.nan
        )
    correlation_table = (
        pd.DataFrame(
            {
                "feature": correlations.index,
                "correlation": correlations.to_numpy(),
                "nonzeroPercent": 100 - feature_zero_percent,
                "uniqueValues": feature_unique,
            }
        )
        .dropna(subset=["correlation"])
        .assign(absCorrelation=lambda frame: frame["correlation"].abs())
        .sort_values("absCorrelation", ascending=False)
        .head(15)
    )

    sample_index = np.random.default_rng(42).choice(
        len(train), size=min(1200, len(train)), replace=False
    )
    signal_features: dict[str, list[dict[str, float]]] = {}
    for feature in correlation_table["feature"].head(8):
        values = np.log1p(
            np.maximum(feature_frame[feature].to_numpy(dtype=float), 0)
        )
        signal_features[str(feature)] = [
            {"x": float(values[index]), "y": float(log_target[index])}
            for index in sample_index
        ]

    row_stats = [
        ("Non-zero feature count", row_nonzero),
        ("Row sum", row_sum),
        ("Largest row value", row_max),
        ("Mean non-zero value", row_mean_nonzero),
    ]
    row_stat_correlations = [
        {
            "feature": name,
            "correlation": float(np.corrcoef(np.log1p(np.maximum(values, 0)), log_target)[0, 1]),
        }
        for name, values in row_stats
    ]

    row_profile_sample = [
        {
            "x": int(row_nonzero[index]),
            "y": float(log_target[index]),
            "target": float(target[index]),
        }
        for index in sample_index
    ]

    predictions = submission["target"].to_numpy(dtype=float)
    ordered_submission = submission.sort_values("target")
    smallest = ordered_submission.head(8)
    largest = ordered_submission.tail(8).sort_values("target", ascending=False)

    return {
        "metrics": {
            "trainRows": int(len(train)),
            "featureCount": int(feature_frame.shape[1]),
            "testRows": int(audit["rows"]),
            "bestRmse": float(audit["selected_oof_log_rmse"]),
            "targetMedian": float(np.median(target)),
            "targetMean": float(np.mean(target)),
            "targetMinimum": float(np.min(target)),
            "targetMaximum": float(np.max(target)),
            "targetZeroCount": int((target == 0).sum()),
            "overallZeroPercent": float((~nonzero_mask).mean() * 100),
            "constantFeatures": int((feature_unique <= 1).sum()),
            "medianNonzeroPerRow": float(np.median(row_nonzero)),
        },
        "target": {
            "rawHistogram": histogram(target),
            "logHistogram": histogram(log_target),
            "quantiles": quantiles(target),
        },
        "sparsity": {
            "featureZeroHistogram": histogram(feature_zero_percent, 20),
            "rowNonzeroHistogram": histogram(row_nonzero, 18),
            "rowProfile": row_profile_sample,
        },
        "signals": {
            "correlations": correlation_table[
                ["feature", "correlation", "nonzeroPercent", "uniqueValues"]
            ].to_dict(orient="records"),
            "featurePoints": signal_features,
            "rowStatistics": row_stat_correlations,
        },
        "models": MODEL_RESULTS,
        "audit": audit,
        "submission": {
            "histogram": histogram(predictions),
            "logHistogram": histogram(np.log1p(predictions)),
            "quantiles": quantiles(predictions),
            "customers": [
                {"id": str(row.ID), "target": float(row.target)}
                for row in submission.itertuples(index=False)
            ],
            "smallest": [
                {"id": str(row.ID), "target": float(row.target)}
                for row in smallest.itertuples(index=False)
            ],
            "largest": [
                {"id": str(row.ID), "target": float(row.target)}
                for row in largest.itertuples(index=False)
            ],
        },
    }


HTML = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Interactive analysis dashboard for the Kaggle Santander Value Prediction Challenge.">
  <title>Santander Value Prediction Dashboard</title>
  <style>
    :root {
      color-scheme: light;
      --paper: #f2efe8;
      --surface: #fbfaf6;
      --ink: #181a1a;
      --muted: #686a66;
      --line: #d4d0c6;
      --soft: #e9e5dc;
      --red: #c9252c;
      --red-dark: #841b21;
      --teal: #146f74;
      --gold: #a57418;
      --shadow: 0 16px 42px rgba(36, 31, 24, .08);
    }

    * { box-sizing: border-box; }
    html { scroll-behavior: smooth; }
    body {
      margin: 0;
      background:
        linear-gradient(rgba(24, 26, 26, .035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(24, 26, 26, .025) 1px, transparent 1px),
        var(--paper);
      background-size: 32px 32px;
      color: var(--ink);
      font-family: "Avenir Next", Avenir, "Segoe UI", sans-serif;
    }

    button, select { font: inherit; }
    button:focus-visible, select:focus-visible { outline: 3px solid rgba(201, 37, 44, .25); outline-offset: 2px; }
    h1, h2, h3, p { margin: 0; }
    .mono { font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace; }
    .shell { width: min(1220px, calc(100% - 36px)); margin: 0 auto; padding: 30px 0 44px; }

    header {
      position: relative;
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 28px;
      align-items: end;
      padding: 18px 0 26px;
      border-bottom: 1px solid var(--ink);
    }
    header::before {
      content: "";
      position: absolute;
      top: 0;
      left: 0;
      width: 74px;
      height: 5px;
      background: var(--red);
    }
    .eyebrow { margin-bottom: 12px; color: var(--red-dark); font-size: .76rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }
    h1 {
      max-width: 850px;
      font-family: Georgia, "Times New Roman", serif;
      font-size: clamp(2.45rem, 6vw, 5.7rem);
      font-weight: 400;
      line-height: .9;
      letter-spacing: -.055em;
    }
    .lede { max-width: 760px; margin-top: 18px; color: var(--muted); font-size: 1rem; line-height: 1.6; }
    .competition-mark {
      display: grid;
      place-items: center;
      width: 132px;
      aspect-ratio: 1;
      border: 1px solid var(--line);
      border-radius: 50%;
      background: rgba(251, 250, 246, .72);
      text-align: center;
      color: var(--muted);
      font-size: .7rem;
      letter-spacing: .08em;
      line-height: 1.45;
      text-transform: uppercase;
      transform: rotate(4deg);
    }
    .competition-mark strong { display: block; color: var(--red); font-family: Georgia, serif; font-size: 1.3rem; font-weight: 400; letter-spacing: 0; }

    .metric-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1px; margin: 24px 0 18px; background: var(--line); border: 1px solid var(--line); box-shadow: var(--shadow); }
    .metric { min-height: 126px; padding: 18px; background: var(--surface); }
    .metric .index { color: var(--red); font-size: .72rem; }
    .metric .label { display: block; margin-top: 17px; color: var(--muted); font-size: .76rem; letter-spacing: .08em; text-transform: uppercase; }
    .metric .value { display: block; margin-top: 7px; font-family: Georgia, serif; font-size: clamp(1.75rem, 3vw, 2.7rem); font-weight: 400; line-height: 1; }

    .tabs { position: sticky; top: 0; z-index: 20; display: flex; flex-wrap: wrap; gap: 6px; padding: 10px 0; background: rgba(242, 239, 232, .92); backdrop-filter: blur(12px); }
    .tab-button { min-height: 39px; padding: 0 16px; border: 1px solid var(--line); border-radius: 999px; background: var(--surface); color: var(--ink); cursor: pointer; }
    .tab-button:hover { border-color: var(--ink); }
    .tab-button[aria-selected="true"] { border-color: var(--ink); background: var(--ink); color: white; }
    .panel { display: none; padding-top: 10px; }
    .panel.active { display: block; animation: reveal .38s ease both; }
    @keyframes reveal { from { opacity: 0; transform: translateY(8px); } }

    .grid { display: grid; grid-template-columns: repeat(12, minmax(0, 1fr)); gap: 14px; align-items: start; }
    .span-4 { grid-column: span 4; }
    .span-5 { grid-column: span 5; }
    .span-6 { grid-column: span 6; }
    .span-7 { grid-column: span 7; }
    .span-8 { grid-column: span 8; }
    .span-12 { grid-column: span 12; }
    .card { overflow: hidden; border: 1px solid var(--line); background: var(--surface); box-shadow: var(--shadow); }
    .card-head { display: flex; justify-content: space-between; gap: 14px; align-items: baseline; padding: 16px 17px 13px; border-bottom: 1px solid var(--line); }
    h2 { font-family: Georgia, serif; font-size: 1.05rem; font-weight: 400; }
    .meta { color: var(--muted); font-size: .74rem; }
    .chart { width: 100%; min-height: 300px; padding: 12px; overflow: hidden; }
    svg { display: block; width: 100%; height: auto; }
    .axis-label { fill: var(--muted); font-size: 11px; }
    .grid-line { stroke: var(--line); stroke-width: 1; }
    .bar-red { fill: var(--red); }
    .bar-teal { fill: var(--teal); }
    .bar-muted { fill: #918e87; }
    .dot { fill: rgba(20, 111, 116, .32); }

    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 12px 16px 0; }
    label { color: var(--muted); font-size: .82rem; }
    select { min-height: 36px; margin-left: 7px; padding: 0 34px 0 10px; border: 1px solid var(--line); border-radius: 3px; background: var(--surface); color: var(--ink); }
    .segmented { display: inline-flex; border: 1px solid var(--line); }
    .segmented button { min-height: 34px; padding: 0 11px; border: 0; border-right: 1px solid var(--line); background: transparent; color: var(--muted); cursor: pointer; }
    .segmented button:last-child { border-right: 0; }
    .segmented button.active { background: var(--soft); color: var(--ink); }

    .fact-list { padding: 7px 17px 13px; }
    .fact { display: flex; justify-content: space-between; gap: 20px; padding: 12px 0; border-bottom: 1px solid var(--line); color: var(--muted); font-size: .85rem; }
    .fact:last-child { border-bottom: 0; }
    .fact strong { color: var(--ink); font-weight: 600; text-align: right; }
    .note { margin: 0 16px 16px; padding: 14px; border-left: 3px solid var(--red); background: var(--soft); color: var(--muted); font-size: .84rem; line-height: 1.55; }

    .prediction-story {
      display: grid;
      grid-template-columns: 1fr 54px 1.65fr 54px 1.25fr 54px 1.2fr;
      align-items: stretch;
      gap: 0;
      padding: 20px;
      background:
        radial-gradient(circle at 12% 20%, rgba(201, 37, 44, .06), transparent 24%),
        var(--surface);
    }
    .story-node {
      position: relative;
      min-height: 190px;
      padding: 16px;
      border: 1px solid var(--line);
      background: rgba(242, 239, 232, .62);
    }
    .story-node::before {
      content: attr(data-step);
      position: absolute;
      top: 11px;
      right: 12px;
      color: var(--red-dark);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: .66rem;
    }
    .story-kicker { color: var(--muted); font-size: .66rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; }
    .story-title { display: block; margin-top: 7px; font-family: Georgia, serif; font-size: 1.06rem; font-weight: 400; line-height: 1.2; }
    .story-arrow { position: relative; display: grid; place-items: center; color: var(--red); font-family: Georgia, serif; font-size: 1.7rem; }
    .story-arrow::before { content: ""; position: absolute; left: 7px; right: 7px; height: 1px; background: var(--line); }
    .story-arrow span { position: relative; padding: 2px 5px; background: var(--surface); animation: arrowPulse 2.4s ease-in-out infinite; }
    @keyframes arrowPulse { 50% { transform: translateX(4px); color: var(--red-dark); } }

    .customer-figure { position: relative; width: 58px; height: 74px; margin: 22px auto 13px; }
    .customer-figure::before { content: ""; position: absolute; left: 18px; width: 22px; height: 22px; border: 2px solid var(--red); border-radius: 50%; background: var(--surface); }
    .customer-figure::after { content: ""; position: absolute; left: 7px; bottom: 0; width: 44px; height: 39px; border: 2px solid var(--red); border-bottom: 0; border-radius: 50% 50% 0 0; background: repeating-linear-gradient(135deg, rgba(201, 37, 44, .11) 0 5px, transparent 5px 10px); }
    .customer-id { display: block; color: var(--muted); font-size: .72rem; text-align: center; }

    .feature-vector { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; margin-top: 16px; }
    .feature-chip { min-width: 0; padding: 7px 8px; border: 1px solid var(--line); background: var(--surface); }
    .feature-chip code { display: block; overflow: hidden; color: var(--muted); font-size: .62rem; text-overflow: ellipsis; }
    .feature-chip strong { display: block; margin-top: 3px; font-family: "SFMono-Regular", Consolas, monospace; font-size: .72rem; font-weight: 500; }
    .feature-more { grid-column: span 2; color: var(--red-dark); font-size: .7rem; text-align: center; }
    .sparsity-meter { height: 5px; margin-top: 12px; background: var(--line); }
    .sparsity-meter span { display: block; width: 96.9%; height: 100%; background: var(--red); }
    .sparsity-caption { display: flex; justify-content: space-between; margin-top: 5px; color: var(--muted); font-size: .61rem; }

    .model-stack { display: grid; gap: 7px; margin-top: 18px; }
    .mini-model { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 10px; color: white; font-size: .68rem; }
    .mini-model:first-child { background: var(--red); }
    .mini-model:last-child { background: var(--teal); }
    .mini-model strong { font-family: Georgia, serif; font-size: 1.1rem; font-weight: 400; }
    .model-caption { margin-top: 9px; color: var(--muted); font-size: .67rem; line-height: 1.4; }

    .value-node { border-color: var(--red); background: var(--ink); color: white; }
    .value-node::before { color: #ef9fa3; }
    .value-node .story-kicker { color: #bbbcb8; }
    .value-node .story-title { color: white; }
    .predicted-value { display: block; margin-top: 29px; color: #fff; font-family: Georgia, serif; font-size: clamp(1.75rem, 3vw, 2.65rem); font-weight: 400; letter-spacing: -.04em; line-height: 1; }
    .prediction-label { display: block; margin-top: 9px; color: #bbbcb8; font-size: .67rem; line-height: 1.4; }

    .customer-lab { display: grid; grid-template-columns: minmax(280px, .85fr) minmax(0, 1.4fr); min-height: 360px; }
    .customer-query { padding: 24px; border-right: 1px solid var(--line); background: var(--soft); }
    .customer-query h3, .customer-result h3 { margin: 0; font-family: Georgia, serif; font-size: 1.35rem; font-weight: 400; }
    .customer-query p { margin-top: 8px; color: var(--muted); font-size: .8rem; line-height: 1.5; }
    .customer-form { margin-top: 25px; }
    .customer-form label { display: block; margin-bottom: 8px; color: var(--red-dark); font-size: .68rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; }
    .customer-input-wrap { position: relative; }
    .customer-input {
      width: 100%;
      height: 48px;
      padding: 0 13px;
      border: 1px solid var(--ink);
      border-radius: 0;
      background: var(--surface);
      color: var(--ink);
      font-family: "SFMono-Regular", Consolas, monospace;
      font-size: .9rem;
    }
    .customer-input:focus { outline: 3px solid rgba(201, 37, 44, .18); outline-offset: 0; }
    .customer-suggestions {
      position: absolute;
      z-index: 30;
      top: calc(100% - 1px);
      left: 0;
      right: 0;
      display: none;
      border: 1px solid var(--ink);
      background: var(--surface);
      box-shadow: var(--shadow);
    }
    .customer-suggestions.open { display: block; }
    .customer-suggestion { display: flex; justify-content: space-between; width: 100%; padding: 9px 11px; border: 0; border-bottom: 1px solid var(--line); background: transparent; color: var(--ink); cursor: pointer; text-align: left; }
    .customer-suggestion:last-child { border-bottom: 0; }
    .customer-suggestion:hover, .customer-suggestion:focus-visible { background: var(--soft); }
    .customer-suggestion code { font-size: .75rem; }
    .customer-suggestion span { color: var(--muted); font-size: .72rem; }
    .customer-actions { display: grid; grid-template-columns: 1fr auto; gap: 8px; margin-top: 10px; }
    .predict-button, .random-button { min-height: 42px; border: 1px solid var(--ink); border-radius: 0; cursor: pointer; }
    .predict-button { background: var(--ink); color: white; }
    .predict-button:hover { background: var(--red-dark); border-color: var(--red-dark); }
    .random-button { padding: 0 13px; background: transparent; color: var(--ink); }
    .random-button:hover { background: var(--surface); }
    .customer-error { min-height: 18px; margin-top: 9px; color: var(--red-dark); font-size: .72rem; }
    .lookup-note { margin-top: 23px; padding-top: 13px; border-top: 1px solid var(--line); color: var(--muted); font-size: .7rem; line-height: 1.5; }

    .customer-result { position: relative; padding: 24px 28px; overflow: hidden; background: var(--surface); }
    .customer-result::after { content: "ŷ"; position: absolute; right: -10px; bottom: -58px; color: rgba(201, 37, 44, .055); font-family: Georgia, serif; font-size: 14rem; line-height: 1; pointer-events: none; }
    .result-id { display: block; margin-top: 10px; color: var(--muted); font-size: .74rem; }
    .result-value { display: block; margin-top: 26px; color: var(--red-dark); font-family: Georgia, serif; font-size: clamp(3rem, 7vw, 5.7rem); font-weight: 400; letter-spacing: -.055em; line-height: .9; }
    .result-unit { display: block; margin-top: 8px; color: var(--muted); font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; }
    .result-metrics { position: relative; z-index: 1; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1px; margin-top: 28px; background: var(--line); border: 1px solid var(--line); }
    .result-metric { padding: 13px; background: var(--surface); }
    .result-metric span { display: block; color: var(--muted); font-size: .66rem; letter-spacing: .06em; text-transform: uppercase; }
    .result-metric strong { display: block; margin-top: 7px; font-family: Georgia, serif; font-size: 1.15rem; font-weight: 400; }
    .prediction-position { position: relative; z-index: 1; margin-top: 24px; }
    .position-labels { display: flex; justify-content: space-between; color: var(--muted); font-size: .62rem; }
    .position-track { position: relative; height: 8px; margin-top: 8px; background: var(--soft); }
    .position-track::before { content: ""; position: absolute; left: 50%; top: -4px; width: 1px; height: 16px; background: var(--muted); opacity: .45; }
    .position-marker { position: absolute; top: -5px; width: 4px; height: 18px; background: var(--red); transform: translateX(-50%); transition: left .35s ease; }
    .position-caption { margin-top: 9px; color: var(--muted); font-size: .69rem; }

    table { width: 100%; border-collapse: collapse; font-size: .83rem; }
    th, td { padding: 10px 13px; border-bottom: 1px solid var(--line); text-align: left; }
    th { color: var(--muted); font-size: .71rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; }
    td:last-child, th:last-child { text-align: right; }
    tbody tr:last-child td { border-bottom: 0; }
    tbody tr:hover { background: var(--soft); }

    .pipeline { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; padding: 18px; }
    .pipeline-step { position: relative; min-height: 120px; padding: 14px; border: 1px solid var(--line); background: var(--soft); }
    .pipeline-step:not(:last-child)::after { content: "→"; position: absolute; right: -17px; top: 44%; z-index: 2; width: 25px; color: var(--red); text-align: center; }
    .pipeline-step span { color: var(--red-dark); font-size: .68rem; letter-spacing: .08em; text-transform: uppercase; }
    .pipeline-step strong { display: block; margin-top: 25px; font-family: Georgia, serif; font-size: 1rem; font-weight: 400; line-height: 1.25; }
    .blend { display: flex; height: 74px; margin: 20px 17px 12px; overflow: hidden; color: white; font-family: Georgia, serif; font-size: 1.1rem; }
    .blend > div { display: flex; align-items: center; justify-content: center; min-width: 52px; }
    .blend-primary { width: 89%; background: var(--red); }
    .blend-secondary { width: 11%; background: var(--teal); }
    .blend-legend { display: flex; flex-wrap: wrap; gap: 14px; padding: 0 17px 17px; color: var(--muted); font-size: .76rem; }
    .swatch { display: inline-block; width: 9px; height: 9px; margin-right: 6px; }

    .status { display: inline-flex; align-items: center; gap: 6px; color: var(--teal); font-weight: 700; }
    .status::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--teal); box-shadow: 0 0 0 4px rgba(20, 111, 116, .12); }
    footer { display: flex; justify-content: space-between; gap: 18px; margin-top: 24px; padding-top: 15px; border-top: 1px solid var(--line); color: var(--muted); font-size: .74rem; }

    @media (max-width: 900px) {
      header { grid-template-columns: 1fr; }
      .competition-mark { display: none; }
      .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .span-4, .span-5, .span-6, .span-7, .span-8 { grid-column: span 12; }
      .pipeline { grid-template-columns: 1fr; }
      .pipeline-step { min-height: 82px; }
      .pipeline-step strong { margin-top: 13px; }
      .pipeline-step:not(:last-child)::after { content: "↓"; right: auto; left: 50%; top: auto; bottom: -18px; }
      .prediction-story { grid-template-columns: 1fr; gap: 0; }
      .story-node { min-height: 150px; }
      .story-arrow { min-height: 44px; transform: rotate(90deg); }
      .story-arrow::before { left: calc(50% - 26px); right: calc(50% - 26px); }
      .customer-lab { grid-template-columns: 1fr; }
      .customer-query { border-right: 0; border-bottom: 1px solid var(--line); }
    }
    @media (max-width: 560px) {
      .shell { width: min(calc(100% - 20px), 1220px); padding-top: 16px; }
      .metric-grid { grid-template-columns: 1fr; }
      .metric { min-height: 105px; }
      .chart { min-height: 270px; padding: 6px; }
      .tabs { top: 0; }
      .tab-button { flex: 1; padding: 0 9px; font-size: .78rem; }
      footer { display: block; }
      footer span { display: block; margin-top: 5px; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header>
      <div>
        <p class="eyebrow">Kaggle / Regression / 2018</p>
        <h1>Santander value prediction</h1>
        <p class="lede">A diagnostic view of a wide, anonymous, highly sparse dataset and the two-model LightGBM ensemble used to predict customer transaction value.</p>
      </div>
      <div class="competition-mark"><div><strong>4,991</strong>anonymous<br>signals</div></div>
    </header>

    <section class="metric-grid" aria-label="Project metrics">
      <div class="metric"><span class="index mono">01</span><span class="label">Training rows</span><strong class="value" id="metric-train"></strong></div>
      <div class="metric"><span class="index mono">02</span><span class="label">Raw features</span><strong class="value" id="metric-features"></strong></div>
      <div class="metric"><span class="index mono">03</span><span class="label">Best OOF log RMSE</span><strong class="value" id="metric-rmse"></strong></div>
      <div class="metric"><span class="index mono">04</span><span class="label">Submission rows</span><strong class="value" id="metric-test"></strong></div>
    </section>

    <nav class="tabs" aria-label="Dashboard sections">
      <button class="tab-button" data-tab="overview" type="button" aria-selected="true">Overview</button>
      <button class="tab-button" data-tab="signals" type="button" aria-selected="false">Signals</button>
      <button class="tab-button" data-tab="model" type="button" aria-selected="false">Model</button>
      <button class="tab-button" data-tab="submission" type="button" aria-selected="false">Submission</button>
    </nav>

    <section class="panel active" id="overview">
      <div class="grid">
        <article class="card span-12">
          <div class="card-head"><h2>What the model predicts</h2><span class="meta">One customer at inference time</span></div>
          <div class="prediction-story" role="img" aria-label="A potential customer's anonymized numerical features are processed by two LightGBM models to estimate transaction value">
            <div class="story-node" data-step="01">
              <span class="story-kicker">Input row</span>
              <strong class="story-title">Potential customer</strong>
              <div class="customer-figure" aria-hidden="true"></div>
              <span class="customer-id mono">ID: 000137c73</span>
            </div>
            <div class="story-arrow" aria-hidden="true"><span>→</span></div>
            <div class="story-node" data-step="02">
              <span class="story-kicker">Observed data</span>
              <strong class="story-title">4,991 anonymous numbers</strong>
              <div class="feature-vector">
                <div class="feature-chip"><code>9fd594eec</code><strong>0</strong></div>
                <div class="feature-chip"><code>f190486d6</code><strong>2.2M</strong></div>
                <div class="feature-chip"><code>6eef030c1</code><strong>0</strong></div>
                <div class="feature-chip"><code>58e2e02e6</code><strong>400K</strong></div>
                <div class="feature-more mono">+ 4,987 more features</div>
              </div>
              <div class="sparsity-meter" aria-hidden="true"><span></span></div>
              <div class="sparsity-caption"><span>zero values</span><strong>96.9%</strong></div>
            </div>
            <div class="story-arrow" aria-hidden="true"><span>→</span></div>
            <div class="story-node" data-step="03">
              <span class="story-kicker">Pattern recognition</span>
              <strong class="story-title">Two-model ensemble</strong>
              <div class="model-stack">
                <div class="mini-model"><span>Row-stat LightGBM</span><strong>89%</strong></div>
                <div class="mini-model"><span>KBest-500 LightGBM</span><strong>11%</strong></div>
              </div>
              <p class="model-caption">Signals combine in log space before conversion back to monetary scale.</p>
            </div>
            <div class="story-arrow" aria-hidden="true"><span>→</span></div>
            <div class="story-node value-node" data-step="04">
              <span class="story-kicker">Model output</span>
              <strong class="story-title">Predicted transaction value</strong>
              <strong class="predicted-value" id="concept-value"></strong>
              <span class="prediction-label">Illustrative output: median prediction across the final test submission</span>
            </div>
          </div>
        </article>
        <article class="card span-12">
          <div class="card-head"><h2>Customer prediction explorer</h2><span class="meta">Final ensemble / 49,342 test customers</span></div>
          <div class="customer-lab">
            <div class="customer-query">
              <h3>Choose a customer</h3>
              <p>Search by the anonymized customer ID used in the Kaggle test dataset.</p>
              <form class="customer-form" id="customer-form">
                <label for="customer-input">Customer ID</label>
                <div class="customer-input-wrap">
                  <input class="customer-input" id="customer-input" type="text" autocomplete="off" spellcheck="false" aria-controls="customer-suggestions" aria-autocomplete="list">
                  <div class="customer-suggestions" id="customer-suggestions" role="listbox" aria-label="Matching customer IDs"></div>
                </div>
                <div class="customer-actions">
                  <button class="predict-button" type="submit">Predict value</button>
                  <button class="random-button" id="random-customer" type="button">Random</button>
                </div>
                <div class="customer-error" id="customer-error" role="status"></div>
              </form>
              <p class="lookup-note">This retrieves the selected customer’s prediction from the validated final ensemble output. The browser does not refit or approximate the model.</p>
            </div>
            <div class="customer-result" aria-live="polite">
              <span class="story-kicker">Selected customer</span>
              <h3>Predicted transaction value</h3>
              <span class="result-id mono" id="result-customer-id"></span>
              <strong class="result-value" id="result-customer-value"></strong>
              <span class="result-unit">model estimate</span>
              <div class="result-metrics">
                <div class="result-metric"><span>Submission percentile</span><strong id="result-percentile"></strong></div>
                <div class="result-metric"><span>Versus median</span><strong id="result-vs-median"></strong></div>
              </div>
              <div class="prediction-position">
                <div class="position-labels"><span>Lower prediction</span><span>Median</span><span>Higher prediction</span></div>
                <div class="position-track"><span class="position-marker" id="position-marker"></span></div>
                <p class="position-caption" id="position-caption"></p>
              </div>
            </div>
          </div>
        </article>
        <article class="card span-7">
          <div class="card-head"><h2>Target distribution</h2><span class="meta">Train / target</span></div>
          <div class="controls"><div class="segmented" aria-label="Target scale"><button class="active" data-target-scale="raw" type="button">Raw</button><button data-target-scale="log" type="button">log1p</button></div></div>
          <div class="chart" id="target-histogram"></div>
        </article>
        <article class="card span-5">
          <div class="card-head"><h2>Dataset anatomy</h2><span class="meta">Why this problem is difficult</span></div>
          <div class="fact-list" id="dataset-facts"></div>
          <p class="note">The matrix is dominated by zeros and the target spans several orders of magnitude. Modeling uses <span class="mono">log1p(target)</span>; row-level statistics recover signal hidden across thousands of anonymous columns.</p>
        </article>
        <article class="card span-6">
          <div class="card-head"><h2>Zeros across features</h2><span class="meta">Share of zero values per column</span></div>
          <div class="chart" id="feature-zero-histogram"></div>
        </article>
        <article class="card span-6">
          <div class="card-head"><h2>Active values per row</h2><span class="meta">Non-zero feature count</span></div>
          <div class="chart" id="row-nonzero-histogram"></div>
        </article>
      </div>
    </section>

    <section class="panel" id="signals">
      <div class="grid">
        <article class="card span-7">
          <div class="card-head"><h2>Strongest individual signals</h2><span class="meta">Pearson r with log1p(target)</span></div>
          <div class="chart" id="correlation-chart"></div>
        </article>
        <article class="card span-5">
          <div class="card-head"><h2>Row-statistic signal</h2><span class="meta">Engineered aggregate features</span></div>
          <div class="chart" id="row-stat-chart"></div>
        </article>
        <article class="card span-7">
          <div class="card-head"><h2>Feature / target explorer</h2><span class="meta">Sample of 1,200 rows</span></div>
          <div class="controls"><label>Feature<select id="feature-select"></select></label></div>
          <div class="chart" id="feature-scatter"></div>
        </article>
        <article class="card span-5">
          <div class="card-head"><h2>Row density / target</h2><span class="meta">Active feature count</span></div>
          <div class="chart" id="row-profile-scatter"></div>
        </article>
        <article class="card span-12">
          <div class="card-head"><h2>Feature audit</h2><span class="meta">Top 15 absolute correlations</span></div>
          <div style="overflow-x:auto"><table><thead><tr><th>Anonymous feature</th><th>Correlation</th><th>Non-zero</th><th>Unique values</th></tr></thead><tbody id="feature-table"></tbody></table></div>
        </article>
      </div>
    </section>

    <section class="panel" id="model">
      <div class="grid">
        <article class="card span-12">
          <div class="card-head"><h2>Model progression</h2><span class="meta">5-fold OOF log RMSE · lower is better</span></div>
          <div class="chart" id="model-chart"></div>
        </article>
        <article class="card span-12">
          <div class="card-head"><h2>Final inference path</h2><span class="meta">Reproducible submission pipeline</span></div>
          <div class="pipeline">
            <div class="pipeline-step"><span>01 / Input</span><strong>4,459 × 4,991 training matrix</strong></div>
            <div class="pipeline-step"><span>02 / Transform</span><strong>Fold-safe filtering + row statistics</strong></div>
            <div class="pipeline-step"><span>03 / Learn</span><strong>Tuned LightGBM + KBest 500</strong></div>
            <div class="pipeline-step"><span>04 / Blend</span><strong>Weighted log-space prediction</strong></div>
            <div class="pipeline-step"><span>05 / Output</span><strong>expm1 + non-negative target</strong></div>
          </div>
        </article>
        <article class="card span-7">
          <div class="card-head"><h2>Ensemble composition</h2><span class="meta">Two complete OOF vectors</span></div>
          <div class="blend"><div class="blend-primary">89%</div><div class="blend-secondary">11%</div></div>
          <div class="blend-legend"><span><i class="swatch" style="background:var(--red)"></i>Tuned LightGBM + row statistics</span><span><i class="swatch" style="background:var(--teal)"></i>LightGBM + KBest 500</span></div>
        </article>
        <article class="card span-5">
          <div class="card-head"><h2>Final fit audit</h2><span class="status">Passed</span></div>
          <div class="fact-list" id="model-audit"></div>
        </article>
      </div>
    </section>

    <section class="panel" id="submission">
      <div class="grid">
        <article class="card span-7">
          <div class="card-head"><h2>Prediction distribution</h2><span class="meta">49,342 test rows</span></div>
          <div class="controls"><div class="segmented" aria-label="Prediction scale"><button class="active" data-submission-scale="raw" type="button">Raw</button><button data-submission-scale="log" type="button">log1p</button></div></div>
          <div class="chart" id="submission-histogram"></div>
        </article>
        <article class="card span-5">
          <div class="card-head"><h2>Prediction quantiles</h2><span class="meta">Distribution checkpoints</span></div>
          <div class="fact-list" id="prediction-quantiles"></div>
        </article>
        <article class="card span-6">
          <div class="card-head"><h2>Highest predictions</h2><span class="meta">Top eight</span></div>
          <table><thead><tr><th>ID</th><th>Predicted target</th></tr></thead><tbody id="highest-table"></tbody></table>
        </article>
        <article class="card span-6">
          <div class="card-head"><h2>Lowest predictions</h2><span class="meta">Bottom eight</span></div>
          <table><thead><tr><th>ID</th><th>Predicted target</th></tr></thead><tbody id="lowest-table"></tbody></table>
        </article>
        <article class="card span-12">
          <div class="card-head"><h2>Submission integrity</h2><span class="status">Validated</span></div>
          <div class="fact-list" id="submission-audit"></div>
        </article>
      </div>
    </section>

    <footer><span>Santander Value Prediction Challenge</span><span class="mono">dashboard generated from train.csv + final submission audit</span></footer>
  </main>

  <script id="dashboard-data" type="application/json">__PAYLOAD__</script>
  <script>
    const DATA = JSON.parse(document.getElementById('dashboard-data').textContent);
    const fmtNumber = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
    const fmtMoney = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
    const escapeHtml = value => String(value).replace(/[&<>"]/g, character => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[character]));
    const compact = value => {
      const abs = Math.abs(value);
      if (abs >= 1e9) return `${(value / 1e9).toFixed(1)}B`;
      if (abs >= 1e6) return `${(value / 1e6).toFixed(1)}M`;
      if (abs >= 1e3) return `${(value / 1e3).toFixed(0)}K`;
      return Number(value).toFixed(abs < 10 && abs !== 0 ? 1 : 0);
    };
    const dims = (width, height, margins = {top: 14, right: 16, bottom: 44, left: 56}) => ({ width, height, margins, innerWidth: width - margins.left - margins.right, innerHeight: height - margins.top - margins.bottom });
    const linear = (value, domainMin, domainMax, rangeMin, rangeMax) => domainMax === domainMin ? (rangeMin + rangeMax) / 2 : rangeMin + (value - domainMin) / (domainMax - domainMin) * (rangeMax - rangeMin);

    function histogramChart(target, bins, options = {}) {
      const d = dims(720, 310);
      const maxCount = Math.max(...bins.map(bin => bin.count), 1);
      const barWidth = d.innerWidth / bins.length;
      const bars = bins.map((bin, index) => {
        const height = linear(bin.count, 0, maxCount, 0, d.innerHeight);
        const x = d.margins.left + index * barWidth + 1;
        const y = d.margins.top + d.innerHeight - height;
        return `<rect class="${options.className || 'bar-red'}" x="${x}" y="${y}" width="${Math.max(1, barWidth - 2)}" height="${height}"><title>${compact(bin.start)}–${compact(bin.end)}: ${fmtNumber.format(bin.count)}</title></rect>`;
      }).join('');
      const ticks = [0, .25, .5, .75, 1].map(portion => {
        const x = d.margins.left + d.innerWidth * portion;
        const first = bins[0].start, last = bins[bins.length - 1].end;
        const value = first + (last - first) * portion;
        return `<line class="grid-line" x1="${x}" y1="${d.margins.top}" x2="${x}" y2="${d.margins.top + d.innerHeight}"/><text class="axis-label" x="${x}" y="${d.height - 15}" text-anchor="middle">${options.log ? value.toFixed(1) : compact(value)}</text>`;
      }).join('');
      document.getElementById(target).innerHTML = `<svg viewBox="0 0 ${d.width} ${d.height}" role="img" aria-label="${options.label || 'Histogram'}">${ticks}${bars}<text class="axis-label" x="16" y="${d.margins.top + d.innerHeight / 2}" transform="rotate(-90 16 ${d.margins.top + d.innerHeight / 2})" text-anchor="middle">${options.countLabel || 'Rows'}</text></svg>`;
    }

    function horizontalBars(target, rows, options = {}) {
      const height = Math.max(285, rows.length * (options.rowHeight || 30) + 45);
      const d = dims(760, height, {top: 10, right: 55, bottom: 25, left: options.left || 210});
      const values = rows.map(options.value || (row => row.value));
      const min = options.min ?? Math.min(0, ...values);
      const max = options.max ?? Math.max(...values, 1);
      const rowHeight = d.innerHeight / rows.length;
      const zero = linear(0, min, max, d.margins.left, d.margins.left + d.innerWidth);
      const content = rows.map((row, index) => {
        const value = (options.value || (item => item.value))(row);
        const end = linear(value, min, max, d.margins.left, d.margins.left + d.innerWidth);
        const x = Math.min(zero, end), width = Math.max(1, Math.abs(end - zero));
        const y = d.margins.top + index * rowHeight + rowHeight * .18;
        const label = (options.label || (item => item.label))(row);
        const display = options.display ? options.display(value) : value.toFixed(3);
        const className = options.color ? options.color(row, index) : (value < 0 ? 'bar-teal' : 'bar-red');
        return `<text class="axis-label" x="${d.margins.left - 9}" y="${y + rowHeight * .45}" text-anchor="end">${escapeHtml(label)}</text><rect class="${className}" x="${x}" y="${y}" width="${width}" height="${rowHeight * .58}"><title>${escapeHtml(label)}: ${display}</title></rect><text class="axis-label" x="${end + (value >= 0 ? 7 : -7)}" y="${y + rowHeight * .45}" text-anchor="${value >= 0 ? 'start' : 'end'}">${display}</text>`;
      }).join('');
      document.getElementById(target).innerHTML = `<svg viewBox="0 0 ${d.width} ${d.height}" role="img" aria-label="${options.aria || 'Horizontal bar chart'}"><line class="grid-line" x1="${zero}" y1="${d.margins.top}" x2="${zero}" y2="${d.margins.top + d.innerHeight}"/>${content}</svg>`;
    }

    function scatterChart(target, points, options = {}) {
      const d = dims(720, 330);
      const xs = points.map(point => point.x), ys = points.map(point => point.y);
      const xMin = Math.min(...xs), xMax = Math.max(...xs), yMin = Math.min(...ys), yMax = Math.max(...ys);
      const circles = points.map(point => {
        const x = linear(point.x, xMin, xMax, d.margins.left, d.margins.left + d.innerWidth);
        const y = linear(point.y, yMin, yMax, d.margins.top + d.innerHeight, d.margins.top);
        return `<circle class="dot" cx="${x}" cy="${y}" r="2.3"><title>${options.xLabel || 'x'}: ${compact(point.x)}; log target: ${point.y.toFixed(2)}${point.target ? `; target: ${fmtMoney.format(point.target)}` : ''}</title></circle>`;
      }).join('');
      const xTicks = [0, .25, .5, .75, 1].map(portion => { const x = d.margins.left + d.innerWidth * portion; const value = xMin + (xMax - xMin) * portion; return `<line class="grid-line" x1="${x}" y1="${d.margins.top}" x2="${x}" y2="${d.margins.top + d.innerHeight}"/><text class="axis-label" x="${x}" y="${d.height - 15}" text-anchor="middle">${compact(value)}</text>`; }).join('');
      const yTicks = [0, .5, 1].map(portion => { const y = d.margins.top + d.innerHeight * (1 - portion); const value = yMin + (yMax - yMin) * portion; return `<line class="grid-line" x1="${d.margins.left}" y1="${y}" x2="${d.margins.left + d.innerWidth}" y2="${y}"/><text class="axis-label" x="${d.margins.left - 8}" y="${y + 4}" text-anchor="end">${value.toFixed(1)}</text>`; }).join('');
      document.getElementById(target).innerHTML = `<svg viewBox="0 0 ${d.width} ${d.height}" role="img" aria-label="${options.aria || 'Scatter plot'}">${xTicks}${yTicks}${circles}<text class="axis-label" x="16" y="${d.margins.top + d.innerHeight / 2}" transform="rotate(-90 16 ${d.margins.top + d.innerHeight / 2})" text-anchor="middle">log1p(target)</text></svg>`;
    }

    document.getElementById('metric-train').textContent = fmtNumber.format(DATA.metrics.trainRows);
    document.getElementById('metric-features').textContent = fmtNumber.format(DATA.metrics.featureCount);
    document.getElementById('metric-rmse').textContent = DATA.metrics.bestRmse.toFixed(4);
    document.getElementById('metric-test').textContent = fmtNumber.format(DATA.metrics.testRows);
    document.getElementById('concept-value').textContent = compact(DATA.audit.prediction_summary.median);

    const customers = DATA.submission.customers;
    const customerMap = new Map(customers.map(row => [row.id.toLowerCase(), row]));
    const sortedCustomerTargets = customers.map(row => row.target).sort((left, right) => left - right);
    const customerInput = document.getElementById('customer-input');
    const customerSuggestions = document.getElementById('customer-suggestions');
    const customerError = document.getElementById('customer-error');
    const customerMedian = DATA.audit.prediction_summary.median;
    const customerMin = DATA.audit.prediction_summary.minimum;
    const customerMax = DATA.audit.prediction_summary.maximum;

    function upperBound(values, target) {
      let low = 0, high = values.length;
      while (low < high) {
        const middle = Math.floor((low + high) / 2);
        if (values[middle] <= target) low = middle + 1;
        else high = middle;
      }
      return low;
    }

    function renderCustomerPrediction(customer) {
      const percentile = upperBound(sortedCustomerTargets, customer.target) / sortedCustomerTargets.length * 100;
      const medianDifference = (customer.target / customerMedian - 1) * 100;
      const logPosition = (Math.log1p(customer.target) - Math.log1p(customerMin)) / (Math.log1p(customerMax) - Math.log1p(customerMin)) * 100;
      document.getElementById('result-customer-id').textContent = `ID ${customer.id}`;
      document.getElementById('result-customer-value').textContent = fmtMoney.format(customer.target);
      document.getElementById('result-percentile').textContent = `${percentile.toFixed(1)}%`;
      document.getElementById('result-vs-median').textContent = `${medianDifference >= 0 ? '+' : ''}${medianDifference.toFixed(1)}%`;
      document.getElementById('position-marker').style.left = `${Math.max(0, Math.min(100, logPosition))}%`;
      document.getElementById('position-caption').textContent = `Higher than ${percentile.toFixed(1)}% of final test predictions.`;
      customerInput.value = customer.id;
      customerError.textContent = '';
      customerSuggestions.classList.remove('open');
    }

    function matchingCustomers(query) {
      const normalized = query.trim().toLowerCase();
      if (!normalized) return [];
      const prefix = [], contains = [];
      for (const customer of customers) {
        const id = customer.id.toLowerCase();
        if (id.startsWith(normalized)) prefix.push(customer);
        else if (id.includes(normalized)) contains.push(customer);
        if (prefix.length >= 6) break;
      }
      return prefix.concat(contains).slice(0, 6);
    }

    function renderCustomerSuggestions() {
      const matches = matchingCustomers(customerInput.value);
      customerSuggestions.innerHTML = matches.map(customer => `<button class="customer-suggestion" type="button" role="option" data-customer-id="${escapeHtml(customer.id)}"><code>${escapeHtml(customer.id)}</code><span>${compact(customer.target)}</span></button>`).join('');
      customerSuggestions.classList.toggle('open', matches.length > 0 && !customerMap.has(customerInput.value.trim().toLowerCase()));
    }

    customerInput.addEventListener('input', () => {
      customerError.textContent = '';
      renderCustomerSuggestions();
    });
    customerSuggestions.addEventListener('click', event => {
      const option = event.target.closest('[data-customer-id]');
      if (!option) return;
      renderCustomerPrediction(customerMap.get(option.dataset.customerId.toLowerCase()));
    });
    document.getElementById('customer-form').addEventListener('submit', event => {
      event.preventDefault();
      const customer = customerMap.get(customerInput.value.trim().toLowerCase());
      if (!customer) {
        customerError.textContent = 'Customer ID not found in the test dataset.';
        return;
      }
      renderCustomerPrediction(customer);
    });
    document.getElementById('random-customer').addEventListener('click', () => {
      renderCustomerPrediction(customers[Math.floor(Math.random() * customers.length)]);
    });
    renderCustomerPrediction(customers[0]);

    const facts = [
      ['Matrix zero share', `${DATA.metrics.overallZeroPercent.toFixed(1)}%`],
      ['Median active values / row', fmtNumber.format(DATA.metrics.medianNonzeroPerRow)],
      ['Constant raw features', fmtNumber.format(DATA.metrics.constantFeatures)],
      ['Median training target', fmtMoney.format(DATA.metrics.targetMedian)],
      ['Target range', `${compact(DATA.metrics.targetMinimum)} — ${compact(DATA.metrics.targetMaximum)}`],
    ];
    document.getElementById('dataset-facts').innerHTML = facts.map(([label, value]) => `<div class="fact"><span>${label}</span><strong>${value}</strong></div>`).join('');

    function renderTarget(scale) { histogramChart('target-histogram', scale === 'raw' ? DATA.target.rawHistogram : DATA.target.logHistogram, {label: 'Training target distribution', log: scale === 'log'}); }
    renderTarget('raw');
    document.querySelectorAll('[data-target-scale]').forEach(button => button.addEventListener('click', () => { document.querySelectorAll('[data-target-scale]').forEach(item => item.classList.remove('active')); button.classList.add('active'); renderTarget(button.dataset.targetScale); }));
    histogramChart('feature-zero-histogram', DATA.sparsity.featureZeroHistogram, {label: 'Feature zero percentage distribution', className: 'bar-teal', countLabel: 'Features'});
    histogramChart('row-nonzero-histogram', DATA.sparsity.rowNonzeroHistogram, {label: 'Non-zero feature counts by row', className: 'bar-muted'});

    horizontalBars('correlation-chart', DATA.signals.correlations.slice(0, 12), {value: row => row.correlation, label: row => row.feature, min: -.22, max: .22, left: 150, display: value => value.toFixed(3), aria: 'Top individual feature correlations'});
    horizontalBars('row-stat-chart', DATA.signals.rowStatistics, {value: row => row.correlation, label: row => row.feature, min: -.55, max: .55, left: 205, rowHeight: 52, display: value => value.toFixed(3), aria: 'Row statistic correlations'});

    const featureSelect = document.getElementById('feature-select');
    Object.keys(DATA.signals.featurePoints).forEach(feature => featureSelect.insertAdjacentHTML('beforeend', `<option value="${escapeHtml(feature)}">${escapeHtml(feature)}</option>`));
    function renderFeatureScatter() { const feature = featureSelect.value; scatterChart('feature-scatter', DATA.signals.featurePoints[feature], {xLabel: `${feature} · log1p`, aria: `${feature} versus target on log scales`}); }
    featureSelect.addEventListener('change', renderFeatureScatter);
    renderFeatureScatter();
    scatterChart('row-profile-scatter', DATA.sparsity.rowProfile, {xLabel: 'Active features', aria: 'Row density versus target'});
    document.getElementById('feature-table').innerHTML = DATA.signals.correlations.map(row => `<tr><td class="mono">${escapeHtml(row.feature)}</td><td>${row.correlation.toFixed(4)}</td><td>${row.nonzeroPercent.toFixed(1)}%</td><td>${fmtNumber.format(row.uniqueValues)}</td></tr>`).join('');

    horizontalBars('model-chart', DATA.models, {value: row => row.rmse, label: row => row.model, min: 1.28, max: 1.80, left: 225, rowHeight: 32, display: value => value.toFixed(4), color: row => row.stage === 'Ensemble' ? 'bar-red' : row.stage === 'Baseline' ? 'bar-muted' : 'bar-teal', aria: 'Model cross-validation progression'});
    const tuned = DATA.audit.fit_audit.find(row => row.component === 'tuned_lightgbm_row_statistics');
    const kbest = DATA.audit.fit_audit.find(row => row.component === 'lightgbm_kbest_500');
    const auditFacts = [
      ['Tuned model features', fmtNumber.format(DATA.audit.feature_counts[0].model_features)],
      ['Reduced model features', fmtNumber.format(DATA.audit.feature_counts[1].model_features)],
      ['Full-data fit time', `${(tuned.fit_seconds + kbest.fit_seconds).toFixed(2)} s`],
      ['Prediction batches / model', fmtNumber.format(DATA.audit.prediction_batches_per_component)],
      ['Fit warnings', fmtNumber.format(tuned.warning_count + kbest.warning_count)],
    ];
    document.getElementById('model-audit').innerHTML = auditFacts.map(([label, value]) => `<div class="fact"><span>${label}</span><strong>${value}</strong></div>`).join('');

    function renderSubmission(scale) { histogramChart('submission-histogram', scale === 'raw' ? DATA.submission.histogram : DATA.submission.logHistogram, {label: 'Submission prediction distribution', log: scale === 'log', className: 'bar-teal'}); }
    renderSubmission('raw');
    document.querySelectorAll('[data-submission-scale]').forEach(button => button.addEventListener('click', () => { document.querySelectorAll('[data-submission-scale]').forEach(item => item.classList.remove('active')); button.classList.add('active'); renderSubmission(button.dataset.submissionScale); }));
    document.getElementById('prediction-quantiles').innerHTML = DATA.submission.quantiles.map(row => `<div class="fact"><span>${row.label}</span><strong>${fmtMoney.format(row.value)}</strong></div>`).join('');
    const predictionRows = rows => rows.map(row => `<tr><td class="mono">${escapeHtml(row.id)}</td><td>${fmtMoney.format(row.target)}</td></tr>`).join('');
    document.getElementById('highest-table').innerHTML = predictionRows(DATA.submission.largest);
    document.getElementById('lowest-table').innerHTML = predictionRows(DATA.submission.smallest);
    const integrityFacts = [
      ['Required schema', DATA.audit.columns.join(', ')],
      ['Pre-write checks', DATA.audit.prewrite_checks_passed ? 'Passed' : 'Failed'],
      ['Read-back checks', DATA.audit.readback_checks_passed ? 'Passed' : 'Failed'],
      ['CSV size', `${(DATA.audit.submission_bytes / 1e6).toFixed(2)} MB`],
      ['SHA-256', DATA.audit.submission_sha256.slice(0, 16) + '…'],
    ];
    document.getElementById('submission-audit').innerHTML = integrityFacts.map(([label, value]) => `<div class="fact"><span>${label}</span><strong class="${label === 'SHA-256' ? 'mono' : ''}">${escapeHtml(value)}</strong></div>`).join('');

    function activateTab(id, updateHash = true) {
      if (!document.getElementById(id)) return;
      document.querySelectorAll('.tab-button').forEach(button => button.setAttribute('aria-selected', String(button.dataset.tab === id)));
      document.querySelectorAll('.panel').forEach(panel => panel.classList.toggle('active', panel.id === id));
      if (updateHash) history.replaceState(null, '', `#${id}`);
    }
    document.querySelectorAll('.tab-button').forEach(button => button.addEventListener('click', () => activateTab(button.dataset.tab)));
    if (location.hash) activateTab(location.hash.slice(1), false);
  </script>
</body>
</html>
'''


def main() -> None:
    payload = json.dumps(build_payload(), separators=(",", ":"))
    DASHBOARD_PATH.write_text(HTML.replace("__PAYLOAD__", payload), encoding="utf-8")
    print(f"Wrote {DASHBOARD_PATH}")


if __name__ == "__main__":
    main()

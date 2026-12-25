"""Build webdemo/data.json from the saved result files in results/ (not in Git).

Only totals are written, never prompts, answers or prices.
Run from the repository root:  python webdemo/build_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finnum.analysis import load_dir  # noqa: E402

RESULTS = ROOT / "results"
TASKS = ["lookup", "mean", "pct_change", "compare", "magnitude", "anomaly"]
STYLES = ["plain", "intl", "indian", "scaled_indian", "scaled_intl"]
FORMATS = ["csv", "markdown", "json"]


def cells(df, models: list[str]) -> list[list[int]]:
    """[model, task, style, format, prompts, correct (tolerant), correct (exact), prompt tokens]"""
    out = []
    for (m, t, s, f), g in df.groupby(["model", "task", "style", "table_format"]):
        out.append([models.index(m), TASKS.index(t), STYLES.index(s), FORMATS.index(f), len(g),
                    int(g["correct_approx"].astype(bool).sum()), int(g["correct"].astype(bool).sum()),
                    int(g["prompt_tokens"].sum())])
    return out


def build() -> dict:
    s1 = load_dir(RESULTS / "preds_full", "zero-shot")
    s3 = load_dir(RESULTS / "retrofit_full_nse", "retrofit")
    models = ["Qwen/Qwen2.5-1.5B-Instruct", "microsoft/Phi-3.5-mini-instruct", "Qwen/Qwen2.5-0.5B-Instruct",
              "HuggingFaceTB/SmolLM2-1.7B-Instruct"]
    methods = ["text", "value_prefix", "xval", "fone", "bittokens", "fone_units"]
    s2: dict = {}
    for p in sorted((RESULTS / "week3_full_cache").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf8"))
        run = s2.setdefault(d["scheme"], [])
        run.append({"id": d["test_id"]["by_task"], "ood": d["test_ood"]["by_task"]})
    return {"tasks": TASKS, "styles": STYLES, "formats": FORMATS,
            "study1": {"models": models, "cells": cells(s1, models)}, "study2": s2,
            "study3": {"methods": methods, "cells": cells(s3, methods)}}


if __name__ == "__main__":
    data = build()
    out = ROOT / "webdemo" / "data.json"
    out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf8")
    print(len(data["study1"]["cells"]), len(data["study3"]["cells"]), {k: len(v) for k, v in data["study2"].items()},
          out.stat().st_size, "bytes")

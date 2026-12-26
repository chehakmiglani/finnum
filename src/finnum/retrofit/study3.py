"""Study 3 follow-up: more seeds, longer training, and a copy test.

Three questions about the single-seed result (replacing digits takes lookup from 100% to 0%):

  seeds  does it hold when training is repeated?   6 methods x 3 training seeds, same questions
  copy   can a model read one encoded number back at all, with no table to search?
  long   does more training fix lookup?            text and fone for 3 and 10 passes

Each job writes to its own folder, so finished jobs are skipped on a re-run and two GPUs can
share one job list:  python -m finnum.retrofit.study3 --work DIR --hours 9
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from finnum.numbers.formats import format_number

from .preprocess import METHODS

# The archived run (seed 0) used NSE data up to this day. Cutting later days off keeps the same
# 180 test questions, because the test period is "the last 120 trading days".
DATA_END = "2026-12-23"
ARCHIVED_TEST_SHA = "20733a01b889064d177ff1a99e943889a1a41b682c1867c03d33a1d33065af78"
COPY_METHODS = ("text", "xval", "fone", "bittokens", "fone_units")
COPY_STYLES = ("plain", "intl", "indian")


@dataclass(frozen=True)
class Job:
    kind: str       # "seeds" | "copy" | "long"
    method: str
    seed: int = 0
    epochs: int = 1
    n_train: int = 0  # copy jobs only: number of training examples

    @property
    def name(self) -> str:
        if self.kind == "copy":
            return f"copy_n{self.n_train}"
        return f"seeds_s{self.seed}" if self.kind == "seeds" else f"long_e{self.epochs}"


def job_list(quick: bool = False) -> list[Job]:
    """Most important first, so a session that runs out of time still answers the main question."""
    if quick:
        return [Job("seeds", "text"), Job("seeds", "fone"), Job("copy", "fone", n_train=64), Job("long", "fone", epochs=2)]
    jobs = [Job("seeds", m, seed=s) for s in (0, 1, 2) for m in METHODS]
    jobs += [Job("copy", m, n_train=n) for n in (5_400, 54_000) for m in COPY_METHODS]
    jobs += [Job("long", m, epochs=e) for e in (3, 10) for m in ("fone", "text")]
    return jobs


def fingerprint(items: list[dict]) -> str:
    """Identifies a set of test questions and their answers."""
    return hashlib.sha256(json.dumps(sorted((i["id"], str(i["gold"])) for i in items)).encode()).hexdigest()


# -------------------------------------------------------------------- copy test
def _copy_item(base: str, value: float, style: str) -> dict:
    # No digits in the wording: every number in a prompt becomes a <num> token.
    prompt = (f"Here is a number: {format_number(value, style)}\n\n"
              "Question: What is the number shown above?\nAnswer with only the number.")
    return {"id": f"{base}|{style}|none", "base_id": base, "task": "copy", "style": style, "table_format": "none",
            "prompt": prompt, "answer_type": "number", "gold": value, "tolerance": 0.005, "options": None}


def build_copy_items(test_prices: pd.Series, n_train: int, n_test: int = 300, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Train on random prices spread evenly over the magnitudes in the data; test on real, unseen prices."""
    rng = random.Random(seed)
    real = sorted({round(float(p), 2) for p in test_prices})
    test_vals = rng.sample(real, min(n_test, len(real)))
    held_out, train = set(real), []
    while len(train) < n_train:
        v = round(10 ** rng.uniform(1.0, 5.3), 2)  # 10.00 to about 2,00,000.00
        if v not in held_out:
            train.append(_copy_item(f"copytrain-{len(train):06d}", v, rng.choice(COPY_STYLES)))
    test = [_copy_item(f"copy-{i:04d}", v, s) for i, v in enumerate(test_vals) for s in COPY_STYLES]
    return train, test


# -------------------------------------------------------------------- running
def prepare(stocks: pd.DataFrame, work: str | Path, quick: bool = False) -> dict:
    """Build every question once and save them, so all jobs and both GPUs see identical data."""
    from .data import build_items, split_by_date

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    stocks = stocks[stocks["date"] <= pd.Timestamp(DATA_END)]
    train, test = build_items(stocks, *((8, 1) if quick else (300, 30)))
    _, test_df = split_by_date(stocks)
    data = {"train": train, "test": test, "prices": [float(p) for p in test_df["close"]]}
    (work / "items.json").write_text(json.dumps(data), encoding="utf8")
    return {"train": len(train), "test": len(test), "data_end": str(stocks["date"].max().date()),
            "same_questions_as_archived_run": fingerprint(test) == ARCHIVED_TEST_SHA}


def run_job(job: Job, work: Path, model_id: str, quick: bool = False) -> None:
    from .lm import RetrofitConfig, run_method

    data = json.loads((work / "items.json").read_text(encoding="utf8"))
    if job.kind == "copy":
        train, test = build_copy_items(pd.Series(data["prices"]), job.n_train, 8 if quick else 300)
        # Prompts are short, so 16 fit in memory at once: same effective batch as the other jobs.
        cfg = RetrofitConfig(model_id=model_id, seed=job.seed, batch_size=16, grad_accum=1, eval_batch=64, max_new_tokens=24)
    else:
        train, test = data["train"], data["test"]
        cfg = RetrofitConfig(model_id=model_id, seed=job.seed, epochs=job.epochs, batch_size=2, grad_accum=8, max_new_tokens=48)
    log = run_method(job.method, train, test, cfg, work / job.name)
    (work / job.name / f"{job.method}_job.json").write_text(json.dumps({**asdict(job), "minutes": log["train_minutes"]}))


def is_done(job: Job, work: Path) -> bool:
    return (work / job.name / f"{job.method}_job.json").exists()


def _claim(job: Job, work: Path) -> bool:
    locks = work / "_locks"
    locks.mkdir(exist_ok=True)
    try:
        os.close(os.open(locks / f"{job.name}_{job.method}", os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def work_through(work: str | Path, model_id: str, hours: float, quick: bool = False) -> None:
    """Take jobs until none are left. No new job starts after ``hours``."""
    work, t0 = Path(work), time.time()
    for job in job_list(quick):
        if is_done(job, work) or not _claim(job, work):
            continue
        if time.time() - t0 > hours * 3600:
            print("TIME LIMIT: run the notebook again to finish the rest", flush=True)
            return
        print(f"\n=== {job.name} {job.method} ===", flush=True)
        try:
            run_job(job, work, model_id, quick)
        except Exception:  # noqa: BLE001 - one failed job must not lose the others
            print(f"FAILED {job.name} {job.method}\n{traceback.format_exc()}", flush=True)


# -------------------------------------------------------------------- results
def load_kind(work: str | Path, kind: str) -> pd.DataFrame:
    """Finished jobs of one kind, with seed / epochs / n_train columns."""
    from finnum.eval.runner import load_predictions

    frames = []
    for f in sorted(Path(work).glob("*/*_job.json")):
        j = json.loads(f.read_text())
        if j["kind"] == kind:
            frames.append(load_predictions(f.parent / f"{j['method']}.jsonl")
                          .assign(seed=j["seed"], epochs=j["epochs"], n_train=j["n_train"]))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def question_bootstrap(df: pd.DataFrame, model: str, baseline: str, score: str = "correct", n_boot: int = 10_000,
                       seed: int = 0) -> tuple[float, float, float]:
    """Accuracy difference (percentage points) and 95% interval, resampling QUESTIONS within each task.

    Renderings and training seeds of one question are averaged first: they are not independent."""
    q = (df[df["model"].isin([model, baseline])].assign(v=lambda d: d[score].astype(float))
         .pivot_table(index=["task", "base_id"], columns="model", values="v"))
    diff = q[model] - q[baseline]
    rng, boot = np.random.default_rng(seed), np.zeros(n_boot)
    for _, g in diff.groupby(level="task"):
        v = g.to_numpy()
        boot += v[rng.integers(0, len(v), (n_boot, len(v)))].sum(axis=1)
    lo, hi = np.quantile(boot / len(diff), [0.025, 0.975])
    return 100 * float(diff.mean()), 100 * float(lo), 100 * float(hi)


def report(work: str | Path) -> str:
    pd.set_option("display.width", 160)
    out = []
    s = load_kind(work, "seeds")
    if len(s):
        for score, label in (("correct", "EXACT"), ("correct_approx", "TOLERANT")):
            by = (100 * s.assign(v=s[score].astype(float)).groupby(["model", "seed"])["v"].mean()).unstack("seed")
            t = by.round(1).add_prefix("seed")
            t["mean"], t["sd"] = by.mean(axis=1).round(1), by.std(axis=1).round(1)
            if "text" in by.index:
                t["vs text"] = ["-" if m == "text" else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*question_bootstrap(s, m, "text", score))
                                for m in by.index]
            out.append(f"1. SEEDS, {label} (%)\n{t.to_string()}")
        task = 100 * s.assign(v=s["correct_approx"].astype(float)).groupby(["model", "task", "seed"])["v"].mean()
        g = task.groupby(["model", "task"])
        cell = g.mean().map("{:.1f}".format) + " +/- " + g.std().map("{:.1f}".format)
        out.append(f"1b. SEEDS BY TASK, TOLERANT (mean +/- sd over seeds)\n{cell.unstack('task').to_string()}")
    c = load_kind(work, "copy")
    if len(c):
        pred, gold = pd.to_numeric(c["pred"], errors="coerce"), pd.to_numeric(c["gold"])
        c = c.assign(exact=c["correct"].astype(float) * 100, within_1pct=((pred - gold).abs() <= 0.01 * gold.abs()) * 100.0)
        out.append("2. COPY ONE NUMBER (%)\n" + c.groupby(["n_train", "model"])[["exact", "within_1pct"]].mean().round(1).to_string())
    parts = [d for d in (s[s["seed"] == 0] if len(s) else s, load_kind(work, "long")) if len(d)]
    if parts:
        d = pd.concat(parts)
        d = d[d["model"].isin(["fone", "text"])]
        t = (100 * d.assign(v=d["correct_approx"].astype(float)).groupby(["model", "epochs", "task"])["v"].mean()).unstack("task")
        out.append(f"3. LONGER TRAINING, seed 0, TOLERANT (%)\n{t.round(1).to_string()}")
    return "\n\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--hours", type=float, default=9.0)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    work_through(a.work, a.model, a.hours, a.quick)


if __name__ == "__main__":
    main()

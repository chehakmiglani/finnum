import json

import pandas as pd
import pytest

from finnum.data import make_sample
from finnum.retrofit import study3 as s3
from finnum.retrofit.preprocess import METHODS, mark, quantities


def test_job_list_is_unique_and_puts_seeds_first():
    jobs = s3.job_list()
    assert len({(j.name, j.method) for j in jobs}) == len(jobs)
    assert [(j.seed, j.method) for j in jobs[:18]] == [(s, m) for s in (0, 1, 2) for m in METHODS]
    assert {(j.method, j.epochs) for j in jobs if j.kind == "long"} == {(m, e) for m in ("text", "fone") for e in (3, 10)}


def test_copy_items_have_one_number_and_no_leakage():
    prices = pd.Series([15.9, 2915.35, 162295.0, 99.5])
    train, test = s3.build_copy_items(prices, 200, 4)
    assert len(train) == 200 and len(test) == 4 * len(s3.COPY_STYLES)
    assert not {i["gold"] for i in train} & set(prices)
    for it in train + test:
        nums = quantities(it["prompt"])
        assert len(nums) == 1 and nums[0].value == pytest.approx(it["gold"], abs=1e-9)
        text, feats = mark(it["prompt"], "fone")
        assert len(feats) == 1 and not any(ch.isdigit() for ch in text)


def test_prepare_cuts_later_days(tmp_path):
    stocks = make_sample(start="2025-10-01", end="2027-01-29")
    assert stocks["date"].max() > pd.Timestamp(s3.DATA_END)
    info = s3.prepare(stocks, tmp_path, quick=True)
    assert info["data_end"] <= s3.DATA_END and info["test"] == 6 * 15
    assert info["same_questions_as_archived_run"] is False  # synthetic data


def test_claim_is_exclusive_and_finished_jobs_are_skipped(tmp_path, monkeypatch):
    ran = []

    def fake(job, work, model_id, quick):
        ran.append((job.name, job.method))
        if job.kind == "copy":
            raise RuntimeError("boom")  # must not stop the jobs after it
        (work / job.name).mkdir(exist_ok=True)
        (work / job.name / f"{job.method}_job.json").write_text("{}")

    monkeypatch.setattr(s3, "run_job", fake)
    s3.work_through(tmp_path, "m", 1, quick=True)
    assert len(ran) == 4
    s3.work_through(tmp_path, "m", 1, quick=True)
    assert len(ran) == 4  # finished, or claimed by another worker


def test_question_bootstrap_and_report(tmp_path):
    rows = {m: [{"id": f"{q}|plain|csv|", "base_id": q, "task": "compare", "style": "plain", "table_format": "csv",
                 "model": m, "output": "", "pred": None, "gold": "A", "correct": ok, "prompt_tokens": 1}
                for q, ok in zip("abcd", oks)] for m, oks in {"text": [1, 1, 1, 1], "fone": [0, 0, 1, 1]}.items()}
    d = tmp_path / "seeds_s0"
    d.mkdir()
    for m, r in rows.items():
        (d / f"{m}.jsonl").write_text("\n".join(json.dumps(x) for x in r))
        (d / f"{m}_job.json").write_text(json.dumps({"kind": "seeds", "seed": 0, "epochs": 1, "n_train": 0, "method": m}))
    diff, lo, hi = s3.question_bootstrap(s3.load_kind(tmp_path, "seeds"), "fone", "text")
    assert diff == -50 and lo == -100 and hi == 0
    assert "-50.0" in s3.report(tmp_path)

# FinNum: how should language models read market numbers?

[![tests](https://github.com/chehakmiglani/finnum/actions/workflows/tests.yml/badge.svg)](https://github.com/chehakmiglani/finnum/actions/workflows/tests.yml)

The same value can reach a language model as `12345678`, `1,23,45,678` or `1.23 crore`. FinNum measures
how much that choice matters, for **accuracy** and for **token cost**, using real prices from India's
National Stock Exchange (NSE).

**[Explore the results](https://chehakmiglani.github.io/finnum/)** · **[Read the paper (PDF)](paper/FinNum_draft.pdf)** · [Markdown version](paper/draft.md) · [How to run it](RUNNING.md)

## Results

| Study | Question | Finding |
|---|---|---|
| **1. Reading** | How well do 4 open models read each number style without training? | Plain digits score 48.9% and Indian commas 45.7%, while Indian commas cost 11–15% more tokens than plain digits |
| **2. Learning** | Which digit grouping works best when a small model is trained from scratch? | Indian grouping: 99.4% on rupee-to-crore conversion, against 26.7% for GPT-4-style grouping |
| **3. Encoding** | Does replacing each number with a single token help? | No. Four such methods score 32–34%, against 64% for plain text, because the model can no longer quote a figure |

![Indian commas score lowest for pretrained models but Indian grouping scores highest for models trained on it](docs/figures/indian_grouping.png)

![Plain text and value prefix score about 63 to 64 percent; four methods that replace digits score 32 to 34 percent](docs/figures/encodings.png)

**In practice:** when prompting today's models with Indian market data, write large values in lakh or crore
words instead of Indian commas. That used 57% fewer tokens on the turnover figures and scored slightly higher (1.8 points).

**Read these with care.** The models are small, and the data covers 15 stocks in one market. Most Study 1
differences are not statistically significant on their own. Study 3 uses one training seed, and our own
method, `fone_units`, did not improve on the FoNE encoding it extends. No grouping in Study 2 handled
numbers longer than those seen in training. The paper lists every limitation.

## What is in the repository

| Part | What it does | Code | Notebook |
|---|---|---|---|
| Benchmark | 6 tasks × 5 number styles × 3 table formats, with token counts | `benchmark/`, `numbers/`, `data/`, `audit/` | command line |
| Study 1 | Zero-shot evaluation of 4 open models | `eval/` | `02_baseline_eval_colab.ipynb` |
| Study 2 | Small GPTs that differ only in digit grouping | `tokexp/` | `03_tokenization_from_scratch_*.ipynb` |
| Study 3 | xVal, FoNE, BitTokens, value prefix and `fone_units` added to Qwen2.5-0.5B with LoRA | `retrofit/` | `04_retrofit_number_encodings_*.ipynb`, `06_study3_more_runs_kaggle.ipynb` |
| Analysis | Significance tests, robustness, cost against accuracy, error types | `analysis.py` | `05_final_analysis_colab.ipynb` |

Code is under `src/finnum/`. The GPU notebooks run on free Google Colab or Kaggle.

## Benchmark tasks

| Task | Example | Answer |
|---|---|---|
| lookup | Closing price of TCS on 2026-08-12? | number |
| pct_change | % change in close from date A to date B? | number (2 dp) |
| mean | Average close over these 7 days? | number (2 dp) |
| compare | Which moved more vs previous close: A or B? | symbol |
| magnitude | Which of these 5 had the highest turnover? (units differ across rows in scaled styles) | symbol |
| anomaly | Was today's volume > 3× the 20-day average? (ambiguous ratios excluded) | yes/no |

## Design decisions

- **Paired design.** Every question exists in all 15 renderings with one gold answer, so styles are
  compared on the *same* questions (exact McNemar, Holm-corrected). A test re-derives every gold answer
  from the rendered prompt text alone.
- **No leakage.** In Study 2, test operands come from values held out of training. In Study 3,
  test questions come only from the last 120 trading days.
- **Fair length test (Study 2).** Random position offsets during training mean longer test numbers
  don't land on untrained position embeddings.
- **Digit-exact FoNE features.** A unit test decodes them back to the original number for values up
  to 10¹².
- **Deviations from the original papers:** xVal is scaled by log-magnitude, because market values span
  10⁻² to 10¹². All encodings are input-side only: answers are generated as text, so one scorer grades
  every method.

## Quick start (laptop, no GPU)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,audit]"
pytest -q                                              # all non-GPU code

python -m finnum sample                                # synthetic data for offline work
python -m finnum build --data data/sample/stocks_sample.csv --n-per-task 50 --out data/benchmark/finnum_sample.jsonl
python -m finnum audit --data data/sample/stocks_sample.csv --bench data/benchmark/finnum_sample.jsonl

# real NSE data (NSE blocks most cloud IPs, so run this on your own machine)
python -m finnum download-nse --start 2023-10-02 --end 2026-10-08 \
    --symbols RELIANCE,TCS,INFY,HDFCBANK,ICICIBANK,SBIN,ITC,LT,MRF,YESBANK
```

## Development

- `scripts/make_notebook*.py` rebuild the Colab notebooks after a code change. Run them from `scripts/`.
- `python scripts/run_offline.py notebooks/*.ipynb` runs the notebooks without a GPU, using fake models.
- `python scripts/make_readme_figures.py` rebuilds the charts above from saved results.
- `python webdemo/build_data.py` rebuilds the data behind the [results page](https://chehakmiglani.github.io/finnum/).

## Data notes

- `DATA_SOURCE = "auto"` uses NSE when it's reachable, otherwise Yahoo Finance. With Yahoo, turnover
  is an approximation, so state the source used in any write-up.
- `data/sample/` is synthetic. Never report it as market data.
- `data/raw/` and `data/private/` are git-ignored.
- Raw model outputs are not in the repository. The paper reports the results in full.

## Citation

Use GitHub's **Cite this repository** button, or [CITATION.cff](CITATION.cff).

## Licence

The code is released under the [MIT licence](LICENSE). It does not cover the paper in `paper/`, or NSE market data, which
belongs to the exchange and is not included here.

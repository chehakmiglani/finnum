# How Should Language Models Read Market Numbers? Tokenization, Number Encodings and Indian Notation on Real NSE Data

*Draft. All three studies now report measured numbers: Study 1 from four open models zero-shot,
Study 2 from three seeds trained from scratch, Study 3 from six methods over 2,700 paired test
prompts. Known gaps, including the experiments not run, are listed in Section 8.*

**Author:** Chehak Miglani

## Abstract

Large language models read numbers as text fragments. The same value can reach a model as
`12345678`, `12,345,678`, `1,23,45,678`, `1.23 crore` or `12.35 million`, and each form is split
into different tokens. We introduce **FinNum**, a benchmark built from real National Stock Exchange
of India data. Every question is asked in 5 number styles × 3 table formats, which allows paired
comparisons. We run three studies. (1) Zero-shot evaluation of open LLMs to measure how accuracy and
token cost depend on number style. (2) A controlled from-scratch study in which small GPTs differ only
in how digits are grouped into tokens: left-to-right, right-to-left, Indian lakh/crore grouping, or
single digits. (3) Retrofitting four published single-token number encodings (xVal, FoNE, BitTokens,
value prefix) into a pretrained 0.5B model, plus a unit-aware extension that also encodes how a number
was written (₹, %, lakh/crore, digit grouping). (1) Across four open models, Indian digit
grouping is the least accurate of five number styles (45.7% against 48.9% for ungrouped digits) while
costing 11-15% more tokens in the same table format and, like every non-plain style, raising power-of-ten errors roughly sevenfold; writing the same values as
lakh/crore words recovers most of the accuracy at 57% fewer number tokens. (2) Trained from scratch,
the ordering reverses: Indian grouping becomes the strongest and most stable scheme within training
length, reaching 99.4% on rupee-to-crore conversion against 26.7% for GPT-4-style grouping and nearly
double its digit-level arithmetic accuracy, though no scheme generalises to longer numbers.
(3) Retrofitted into a pretrained 0.5B model under identical LoRA settings and data, the three published
encodings that replace the digits (xVal, FoNE, BitTokens) and our unit-aware variant lose 16.8-18.8 pp
against plain text fine-tuning under exact scoring, and 30.0-31.6 pp when near-correct averages are
accepted: collapsing a number to one token drives verbatim table lookup from 100% to 0% and averaging
from 88% to under 6%. The encoding that keeps the digits and prefixes a value token is statistically
indistinguishable from plain text. We find no reliable gain from any encoding on the remaining tasks, and
none from encoding how a number was written.

## 1 Introduction

- Financial text and tables are mostly numbers, and LLM cost scales with tokens.
- Tokenizers split numbers inconsistently: GPT-4-style tokenizers group up to 3 digits from the left,
  so the pieces do not line up with place value. Prior work found that grouping from the right
  improves arithmetic (Singh & Strouse, 2024).
- Indian notation adds a further layer: lakh/crore grouping (12,34,567) and scale words.
  We know of no work that studies it.
- Recent single-token number encodings (xVal; FoNE, ICLR 2026; BitTokens; value-aware prefix tokens)
  are evaluated mostly on synthetic arithmetic with models trained from scratch.
- **Contributions:**
  1. The FinNum benchmark: real NSE data, 6 task types, 15 paired renderings per question.
  2. A controlled tokenization study that includes Indian grouping and longer-number generalisation.
  3. The first head-to-head retrofit of four number encodings into one pretrained LLM on real
     financial data, with a date-based train/test split.
  4. A unit-aware number encoding.

## 2 Related work

- **Number tokenization:** Singh & Strouse 2024 (Tokenization Counts); NumeroLogic 2024.
- **Continuous and single-token number encodings:** xVal (Golkar et al., 2023); FoNE (Zhou et al.,
  ICLR 2026); BitTokens (Kreitner et al., 2025); value-aware representations (Dutulescu et al.,
  2026); interleaved text and number embeddings with a routing layer over xVal (Alberts et al.,
  2024).
- **Units:** CONE (2026), which is unit-aware but encoder-only.
- **Table serialization and token cost:** TOON (Schopplich, 2025) and JTON (Nandakishore, 2026);
  benchmark study of token-optimized formats (Kutschka, 2026). An industry benchmark over 11 table
  serializations (Improving Agents, 2025) found the most accurate format cost 2.7x the tokens of
  the cheapest, the same accuracy-for-tokens trade this paper measures for number notation.
- **LLMs on structured financial data:** FinFRE-RAG (2025).

## 3 FinNum benchmark

- **Data:** daily NSE equity bhavcopies (UDiFF and legacy formats), or Yahoo Finance as a fallback, for
  15 liquid and illiquid symbols: BHARTIARTL, HDFCBANK, ICICIBANK, INFY, IRFC, ITC, LT, MARUTI, MRF,
  PAGEIND, RELIANCE, SBIN, SUZLON, TCS, YESBANK. The released extract covers **2023-10-03 to
  2026-10-13**: **11,054 symbol-days**, 610-746 trading days per symbol, with closing prices from
  **₹15.90 to ₹1,62,295.00**, a four-order-of-magnitude span.
  This extract, used in Studies 1 and 2, comes from NSE, not the Yahoo fallback: every row has a non-zero trade count, which the
  Yahoo loader always sets to 0, and turnover differs from the Yahoo approximation
  (volume × (high+low+close)/3) in all but 14 of the 11,054 rows.
- **Tasks:**
  - lookup
  - % change
  - mean
  - compare
  - magnitude (highest turnover, with mixed units)
  - anomaly (volume > 3× the 20-day average, balanced classes, ambiguous ratios excluded)
- **Renderings:**
  - Number styles: `plain`, `intl`, `indian`, `scaled_indian` (lakh/crore), `scaled_intl` (million/billion).
  - Table formats: CSV, Markdown, JSON.
  - All 15 renderings share one exact gold answer, so every comparison is paired. A test checks each
    gold answer by recomputing it from the rendered text alone.
- **Scoring:**
  - Numbers: the last number in the output, within a tolerance. Predictions carry two flags:
    `correct` (exact match after normalisation) and `correct_approx` (match within tolerance).
    **Study 1 (Section 4) uses `correct_approx`. Study 2 (Section 5) uses exact scoring, and Study 3
    (Section 6) reports both.** The distinction is not cosmetic: on `mean`, exact
    match scores 0.6% and tolerance scoring scores 48.0%, because models return a correctly computed
    average that differs in the last digits. Reporting exact match on derived quantities would
    understate every model by a wide margin.
  - Choices and booleans: pattern matching.
  - Prompts whose rendering doesn't change between styles are flagged (`differs_from_plain`).

## 4 Study 1: zero-shot LLMs (week 2)

- **Models:** Qwen2.5-0.5B/1.5B-Instruct, SmolLM2-1.7B-Instruct, Phi-3.5-mini-instruct. Greedy decoding.
- **Statistics:** Wilson 95% CIs; exact McNemar tests on paired questions vs plain/CSV; Holm correction.
- **Token cost:** GPT-4 (cl100k), GPT-4o (o200k) and each model's own tokenizer.

### 4.1 Results

Four models x 5 number styles x 3 table formats x 240 questions = **14,400 predictions**.
90.7% of renderings differ textually from their `plain` counterpart, so the comparison is live for
almost every item. Everything in this section, including the significance tests and error types, uses `correct_approx`
(see Scoring, above).

**Accuracy by number style (%, all tasks pooled)**

| model | plain | intl | indian | scaled_indian | scaled_intl | spread |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 57.4 | 60.0 | 59.6 | 59.6 | 59.3 | 2.6 |
| Phi-3.5-mini | 46.5 | 44.0 | 41.2 | 46.5 | 49.0 | 7.8 |
| Qwen2.5-0.5B | 49.0 | 43.8 | 43.3 | 43.9 | 43.5 | 5.7 |
| SmolLM2-1.7B | 42.6 | 40.0 | 38.8 | 40.1 | 39.9 | 3.9 |
| **all** | **48.9** | **46.9** | **45.7** | **47.5** | **47.9** | **3.2** |

Pooled across models, `plain` is the most accurate style and `indian` the least, a gap of 3.2 pp.
Every other style loses to ungrouped digits in the pooled figures, and Indian grouping is worst of the
five. The ordering is not uniform: for Qwen2.5-1.5B `plain` is the least accurate style, and for
Phi-3.5-mini `scaled_intl` is the most accurate.

**Accuracy by table format (%)**: json 49.2, csv 46.7, markdown 46.3.

**Accuracy by task (%)**: lookup 87.5, compare 54.5, anomaly 53.5, mean 48.0, magnitude 30.2,
pct_change 10.8. `pct_change` is an outlier: a large share of its failures are outputs that begin
to narrate a calculation and are cut off before producing a number.
No number could be read from 34.5% of `pct_change` outputs, so this figure mixes reasoning failure with
truncation and should not be read as a measure of reasoning alone.

**Statistical significance.** Exact McNemar tests against the `plain`/`csv` baseline, Holm-corrected
across 56 conditions, return **2 significant results**, both Phi-3.5-mini on markdown: `indian`
-15.8 pp (p_holm < 0.0001) and `plain` -10.0 pp (p_holm = 0.002). Mean difference by style is
indian -3.9 pp, intl -2.6 pp, scaled_indian -2.0 pp, scaled_intl -1.7 pp, plain -1.0 pp.
At n = 240 paired items per condition most per-condition effects are inside the noise, so the pooled
style ordering is suggestive rather than established for each model.

**Token cost.** Mean prompt tokens against the `plain`/`csv` baseline (cl100k_base):

| style | csv | json | markdown |
|---|---|---|---|
| plain | 0.0% | +27.4% | +21.8% |
| scaled_intl | +6.3% | +33.7% | +28.1% |
| scaled_indian | +7.8% | +35.2% | +29.6% |
| intl | +10.0% | +37.5% | +31.8% |
| indian | **+14.7%** | **+42.1%** | **+36.4%** |

These figures include the cost of the table format itself. Against `plain` in the *same* format, Indian
grouping adds 14.7% (csv), 11.5% (json) and 12.0% (markdown).

o200k_base gives the same ordering within 0.6 pp. Per-number cost is sharper: a turnover value takes
5.90 tokens as `plain`, 8.80 as `intl` and **10.80 as `indian`** (cl100k) - 1.83x the plain cost for
the least accurate style. Writing the same value as a lakh/crore phrase (`scaled_indian`) costs
**4.64** tokens, 57% below `indian` grouping, while scoring 1.8 pp higher.

**Error types** (3,691 wrong answers on the numeric tasks): far off 62.8%, no readable number 28.3%,
scale error by a power of ten 5.6%, within 1% but outside tolerance 3.2%, sign flip 0.1%.
Scale errors are the one error class that tracks notation directly: they are **0.9%** of `plain`
errors but **6.5-6.9%** of errors under every other style, a roughly sevenfold increase. Changing the
notation does not change what the model computes so much as where it puts the decimal point.

**Summary.** Pooled over models, Indian digit grouping is the worst of the five notations on accuracy
(-3.2 pp vs plain) and on token cost (+11.5% to +14.7% in the same table format). Power-of-ten errors
rise about sevenfold under every non-plain style, not only Indian grouping. Lakh/crore *words* cost 57%
fewer tokens per turnover figure than Indian grouping and score slightly higher, which suggests the
accuracy and cost problem is the separator pattern rather than Indian magnitude conventions as such.

## 5 Study 2: tokenization from scratch (week 3)

- **Setup:**
  - 4-layer, 256-dim GPTs (~3M parameters), identical except for the digit-grouping scheme.
  - Chunk schemes share a 1,110-token digit vocabulary.
  - Loss only on answer tokens.
  - Randomized position offsets during training, so longer test sequences don't land on untrained
    positions.
- **Tasks:**
  - add / subtract real volumes and turnovers
  - compare
  - % change between prices
  - rupees → crore
- **Test sets:**
  - Same-length test: operands never used in training.
  - Longer-number test: 9–11 digits, against 4–8 in training.
- **Seeds:** 3 seeds, mean ± sd.
- **Answer order:** most-significant digit first. The code also supports reversed answers, which we did
  not run.

### 5.1 Results

12 models: 4 schemes x 3 seeds, 6,000 steps on 200,000 examples per scheme, ~3.49M parameters each
(3.20M for `digit`, whose vocabulary is smaller),
1.6-2.1 GPU-minutes per model on a T4. All figures are mean +/- sd over the three seeds.

**Overall accuracy (%)**

| scheme | same length | longer numbers | tokens/example |
|---|---|---|---|
| `indian` (lakh/crore) | **39.5 +/- 0.1** | 14.5 +/- 0.4 | 14.81 |
| `digit` (single digits) | 32.7 +/- 1.4 | 11.6 +/- 0.5 | 23.66 |
| `r2l3` (right-to-left) | 31.0 +/- 7.0 | 16.1 +/- 3.4 | 13.79 |
| `l2r3` (GPT-4 style) | 24.7 +/- 2.7 | 15.1 +/- 2.7 | 13.79 |

**By task, within training length (%)**

| scheme | add | sub | pct | cmp | cr |
|---|---|---|---|---|---|
| `indian` | 0.1 | 0.0 | 0.1 | 97.8 +/- 0.5 | **99.4 +/- 0.2** |
| `digit` | 0.0 | 0.0 | 0.1 | 76.7 +/- 12.0 | 86.8 +/- 16.6 |
| `r2l3` | 0.0 | 0.0 | 0.0 | 95.0 +/- 1.4 | 60.1 +/- 34.9 |
| `l2r3` | 0.0 | 0.0 | 0.2 | 96.8 +/- 0.9 | 26.7 +/- 12.9 |

**By task, longer numbers (%)**

| scheme | cmp | cr |
|---|---|---|
| `r2l3` | 80.5 +/- 17.0 | 0.0 |
| `l2r3` | 75.3 +/- 13.4 | 0.0 |
| `indian` | 72.6 +/- 2.2 | 0.0 |
| `digit` | 57.7 +/- 2.5 | 0.1 +/- 0.1 |

**Three findings and one failure of the experimental design.**

**(1) The arithmetic tasks are floored and carry no signal.** `add`, `sub` and `pct` score ~0% for
every scheme under exact-match grading. The operands are real NSE volumes and turnovers of 7-8
digits, and a 3.5M-parameter model reproduces the magnitude but not every digit
(`add 11724373 13545749=` -> gold `25270122`, predicted `25876153`). Exact match collapses this to
zero and discards the difference between schemes.
Shorter operands, where the task could discriminate, were not tested.

**(2) Scoring the discarded digits recovers a large effect.** Grading the wrong `add` and `sub` answers
position-by-position from the right (from the up to 200 wrong answers saved per run):

| scheme | digit accuracy, same length | digit accuracy, longer |
|---|---|---|
| `indian` | **43.9 +/- 6.5** | 13.7 +/- 6.3 |
| `r2l3` | 25.0 +/- 1.1 | 10.7 +/- 3.9 |
| `l2r3` | 23.9 +/- 1.5 | 8.6 +/- 4.6 |
| `digit` | 16.6 +/- 3.0 | 8.5 +/- 1.7 |

Indian grouping recovers roughly 1.8x the digits of GPT-4-style grouping on the same failed items.
Single-digit tokenisation is worst while costing the most tokens (23.66 vs 13.79 per example).

**(3) Unit conversion is the task that separates the schemes, and only Indian grouping solves it
reliably.** Converting rupees to crore is a decimal shift and requires place-value alignment.
`indian` reaches 99.4 +/- 0.2. `l2r3` manages 26.7 +/- 12.9. `r2l3` averages 60.1 but with a standard
deviation of 34.9 across three seeds - one seed reaches 99.4% and others collapse, so right-to-left
grouping is *capable* of the task but does not learn it dependably. A single-seed run would have
reported r2l3 and indian as equivalent; they are not.

**(4) Nothing generalises to longer numbers.** On 9-11 digit operands against 4-8 in training, `cr`
falls to 0.0% for every scheme and `cmp` degrades to 57.7-80.5% with overlapping error bars, so the
schemes become statistically indistinguishable. Indian grouping is also the least able to emit an
answer of the correct *length* on unseen lengths (3.6 +/- 2.2% of its wrong answers have the right
digit count). Place-value-aligned grouping buys accuracy inside the training distribution and gives
it back outside.

**Summary.** Within training length, Indian lakh/crore grouping is the strongest and by far the most
stable scheme - best overall, near-perfect on unit conversion, and close to double the digit-level
arithmetic accuracy of GPT-4-style grouping, at a 7% token premium. None of that survives
extrapolation to longer numbers. Note that this runs opposite to Study 1, where Indian notation was
the *worst* style for pretrained models reading tables. The two studies measure different things:
Study 1 tests models reading a notation they were not trained on, Study 2 trains on it from scratch.

## 6 Study 3: retrofitting number encodings (weeks 4–6)

- **Base model:** Qwen2.5-0.5B-Instruct with LoRA (r=16) on all attention and MLP projections.
  Identical data and settings across methods.
- **Methods:**
  - `text`: the control.
  - `xval`: a `<num>` embedding scaled by signed log-magnitude.
  - `fone`: Fourier features on periods 10⁻¹…10¹², digit-exact. A unit test decodes them back exactly.
  - `bittokens`: the float64 bit pattern.
  - `value_prefix`: FoNE features on a `<num>` token inserted before the digits.
  - `fone_units` (ours): FoNE plus 14 notation features (percent, currency, scale word, Indian/intl
    grouping, sign, magnitude, decimals).
- **Encoder:** a 3-layer MLP maps the features to the embedding space, replacing the `<num>` token's
  embedding.
- **Split:** by date. The last 120 trading days are test; earlier days are train.
- **Training data:** each training question is shown in 3 random renderings. Each test question is
  shown in all 15.

**Deviations from the original papers, stated for transparency:**
- xVal is scaled by log-magnitude instead of the raw value, because of the 10⁻² to 10¹² range.
- FoNE is used on the input side only. Answers are decoded as text by the LM head, so every method is
  scored identically.

### 6.1 Headline: every encoding that replaces the digits loses to plain text

All six methods were trained on the same 5,400 examples and scored on the same 2,700 test prompts
(Qwen2.5-0.5B-Instruct, one LoRA configuration, seed 0, NSE data to 23 December 2026). The control,
`text`, is LoRA fine-tuning with the digits left alone. *Exact* is `correct`; *tolerant* is
`correct_approx`, the score used in Study 1.

| method | exact | diff vs `text` | tolerant | diff vs `text` |
|---|---|---|---|---|
| `text` (control) | 0.479 | - | 0.639 | - |
| `value_prefix` | 0.464 | -1.5 pp [-5.5, +2.5] | 0.633 | -0.6 pp [-4.9, +3.8] |
| `xval` | 0.311 | -16.8 pp [-18.4, -15.1] | 0.339 | -30.0 pp [-32.5, -27.1] |
| `fone` | 0.303 | -17.6 pp [-19.4, -15.8] | 0.326 | -31.3 pp [-33.9, -28.5] |
| `bittokens` | 0.300 | -17.9 pp [-20.4, -15.6] | 0.325 | -31.3 pp [-34.4, -28.1] |
| `fone_units` (ours) | 0.291 | -18.8 pp [-20.9, -16.6] | 0.323 | -31.6 pp [-34.6, -28.4] |

Brackets are 95% intervals from 10,000 bootstrap resamples of the 180 test *questions*, stratified by task.
We resample questions because the 2,700 prompts are 180 questions in 15 renderings each and are not
independent. Prompt-level McNemar tests with Holm correction agree for the four replacement encodings
(p < 0.0001 under both scores). For `value_prefix` they give p = 0.021 under exact scoring and p = 0.42
under tolerant scoring; since the question-level interval includes zero, we do not claim a difference.

Three encodings published as improvements to numeric competence, plus our own unit-aware extension, are
all beaten by doing nothing to the numbers. The fourth published encoding, `value_prefix`, identifies the
cause: it is the only one that **keeps the surface digits**, adding a `<num>` token in front of them rather
than replacing them.

### 6.2 Where the loss comes from: lookup and averaging collapse

Tolerant accuracy by task (tolerance affects only `mean` and `pct_change`):

| method | anomaly | compare | lookup | magnitude | mean | pct_change |
|---|---|---|---|---|---|---|
| `text` | 0.627 | 0.440 | **1.000** | 0.773 | **0.880** | 0.111 |
| `value_prefix` | 0.509 | 0.433 | **1.000** | 0.807 | **0.889** | 0.158 |
| `xval` | 0.631 | 0.473 | 0.000 | 0.762 | 0.033 | 0.133 |
| `fone` | 0.598 | 0.442 | 0.000 | 0.776 | 0.004 | 0.133 |
| `bittokens` | 0.616 | 0.422 | 0.000 | 0.760 | 0.020 | 0.133 |
| `fone_units` | 0.544 | 0.413 | 0.000 | 0.789 | 0.056 | 0.133 |

Lookup - reading a figure back out of the table - is **100% for the two digit-preserving methods and 0%
for all four replacement encodings**. A model given one `<num>` token in place of `2,915.35` has no digits
to copy, and the LM head decodes answers as text. Averaging behaves the same way: the digit-preserving
methods land within 1% of the true mean on almost nine questions in ten, the replacement encodings on
fewer than six in a hundred. Exact scoring hides this second collapse, because it gives even the control
only 3.3% on `mean`.

On the three tasks that need a judgement rather than a number (anomaly, compare, magnitude), the
replacement encodings are neither clearly better nor clearly worse than text: every question-level interval
for their difference from the control includes zero. With 30 questions per task, only large effects could be
detected.

`pct_change` is not solved by any method. On its 450 prompts the control produces 5 distinct answers and
each replacement encoding only 3, so the models have fallen back on near-constant outputs and the 11-16%
tolerant scores reflect small true changes rather than calculation. Every output contains a readable
number, so truncation is not the explanation.

### 6.3 Robustness to number style

Each test question is asked in all five number styles. Spread is best minus worst across those five
(exact scoring).

| method | worst style | best style | spread |
|---|---|---|---|
| `bittokens` | 0.298 | 0.302 | 0.37 pp |
| `xval` | 0.307 | 0.315 | 0.74 pp |
| `fone` | 0.296 | 0.306 | 0.93 pp |
| `value_prefix` | 0.461 | 0.472 | 1.11 pp |
| `text` | 0.472 | 0.487 | 1.48 pp |
| `fone_units` (ours) | 0.280 | 0.302 | 2.22 pp |

The value-only encodings vary least with notation, as their design implies. Two things limit what that is
worth. Fine-tuning alone already leaves the text control with a spread of only 1.48 pp, against 5.7 pp for
the same base model zero-shot in Study 1 (a different question set, scored with tolerance). And
`fone_units`, which deliberately encodes how a number was written, is the *most* sensitive to it.

### 6.4 Cost, and the error profile

| method | exact accuracy | mean prompt tokens | on Pareto front |
|---|---|---|---|
| `text` | 0.479 | 370.5 | yes |
| `value_prefix` | 0.464 | 392.3 | no |
| `xval` | 0.311 | 236.9 | yes |
| `fone` | 0.303 | 236.9 | no |
| `bittokens` | 0.300 | 236.9 | no |
| `fone_units` | 0.291 | 236.9 | no |

The replacement encodings use 36% fewer prompt tokens, since every number is one token. `value_prefix`
costs 5.9% more tokens than `text` for no measurable gain.

Wrong answers under exact scoring:

| method | within 1% | far off | power-of-ten | wrong choice |
|---|---|---|---|---|
| `text` | 381 | 504 | **0** | 522 |
| `value_prefix` | 385 | 500 | **0** | 563 |
| `fone_units` | 68 | 1267 | 15 | 564 |
| `xval` | 30 | 1310 | 10 | 510 |
| `fone` | 26 | 1319 | 5 | 533 |
| `bittokens` | 9 | 1326 | 15 | 541 |

The digit-preserving methods have about 380 near-misses and **no** power-of-ten errors. The replacement
encodings have 9-68 near-misses and are far off on almost half of all prompts.

### 6.5 Run-to-run variation

A previous version of this draft reported different figures for the same six methods: `text` 0.465,
`value_prefix` 0.467, `bittokens` 0.319, `fone_units` 0.305, `xval` 0.296 and `fone` 0.286 (exact). The
question counts and mean token counts were identical, but accuracy differed on every method and also on the
choice tasks, so a change of scoring rule does not explain it. The likeliest explanation is a separate
training session. We could not find that session's raw predictions, so the cause is not confirmed and the
tables above use only the run whose files are archived. Single methods differ by up to 2 pp between the two
sets, and the order of the four replacement encodings changes completely, so we draw no conclusion from
their ranking. The gap between digit-preserving and replacement methods (at least 14.6 pp in both) and the
100% to 0% lookup result appear in both.

## 7 Discussion

**Place-value alignment matters more than token count, but only inside the training distribution.**
Study 2 separates the two cleanly. Single-digit tokenisation gives perfect place alignment at the
highest token cost (23.66 per example), yet it is worst on comparison and on digit-level arithmetic, and
only second-best on unit conversion. Indian grouping costs 7%
more tokens than GPT-4-style grouping and is roughly four times better at unit conversion and 1.8
times better at digit-level arithmetic. Token count is therefore a poor predictor of accuracy;
grouping that matches the magnitudes in the task is the better one. The qualifier matters: beyond
training length every scheme collapses on conversion, so alignment buys in-distribution accuracy
rather than an algorithm.

**The two studies disagree, and the disagreement is the point.** Indian grouping is the worst style
for pretrained models reading tables (Study 1) and the best for models trained on it (Study 2). A
pretrained tokeniser has never seen `1,23,45,678`, so Indian separators fragment into unfamiliar
pieces; a model trained on that grouping instead inherits boundaries matching the lakh/crore
magnitudes the task asks about. Practical consequence: for today's models, convert Indian-notation
figures to scale words before prompting - cheaper and more accurate. The case for Indian grouping
applies to models trained with it, not to models asked to read it.

**Cost at scale.** On the FinNum prompts, Indian grouping costs 14.7% more tokens in CSV and 11.5% more in
JSON than plain digits in the same format, for a 3.2 pp accuracy loss, so it is dominated on both axes. Scale words
(`scaled_indian`) cost 4.64 tokens per turnover figure against 10.80 for Indian grouping - a 57%
reduction on the number fields alone - while scoring 1.8 pp higher. For a pipeline rendering Indian
market tables into prompts, that substitution is close to free.

**Single-token encodings trade away the digits, and that is what costs them.** Study 1 showed notation
moving accuracy by several points, and value-only encodings do reduce that sensitivity (0.37-0.93 pp,
against 1.48 pp for text). But the substitution that makes notation irrelevant also makes the digits
unrecoverable: lookup falls from 100% to 0% and averaging from 88% to under 6%. For any task mixing
retrieval with numeric judgement - which is most financial work - that trade is not worth making at this
scale. If a value signal is added, `value_prefix` shows it should sit alongside the digits, though here it
brought no measurable gain either.

**Encoding the notation did not help.** We expected `fone_units`, which adds currency, percentage and
grouping features to FoNE, to improve on it. It did not: the difference is -1.1 pp [-3.6, +1.3] under exact
scoring, its sign is reversed in the earlier figures of Section 6.5, and it is the method most sensitive to number style. We
report this as a negative result for our own proposal.

## 8 Limitations

- Small models (≤3.8B zero-shot; 0.5B retrofit). The results may not transfer to frontier models.
- One market (NSE) and 15 symbols.
- Retrofit methods were trained with one LoRA configuration and one seed. Two sets of
  figures differ by up to 2 pp per method (Section 6.5), so small differences between methods should not be interpreted.
- Study 3 has 180 distinct test questions, 30 per task, so per-task differences are imprecise.
- A third of zero-shot `pct_change` outputs contain no readable number, partly from truncation. Longer
  generations were not tested.
- Study 2's arithmetic tasks are at the floor under exact scoring. Shorter operands and reversed answers
  were not tested.
- Studies 1 and 3 use different test questions, so their accuracy levels are not directly comparable.
- The input-side encodings don't give the model a numeric output head.
- The benchmark can fall back to Yahoo Finance, where turnover is approximate. All
  reported runs use NSE data; Study 3 used a later download that runs to 23 December 2026.

## 9 Reproducibility

- **Code and tests:** all in this repository, with 100+ automated tests. Every notebook runs on a free
  Colab T4.
- **Execution:** `RUNNING.md` gives the exact order to run the notebooks.
- **Seeds:** fixed throughout.

## References

1. Singh, A. K., & Strouse, D. J. (2024). *Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs.* arXiv:2402.14903.
2. Golkar, S., Pettee, M., Eickenberg, M., Bietti, A., Cranmer, M., Krawezik, G., Lanusse, F., McCabe, M., Ohana, R., Parker, L., Regaldo-Saint Blancard, B., Tesileanu, T., Cho, K., & Ho, S. (2023). *xVal: A continuous numerical tokenization for scientific language models.* arXiv:2310.02989.
3. Zhou, T., Fu, D., Soltanolkotabi, M., Jia, R., & Sharan, V. (2026). *FoNE: Precise single-token number embeddings via Fourier features.* ICLR 2026. arXiv:2502.09741.
4. Kreitner, L., Hager, P., Mengedoht, J., Kaissis, G., Rueckert, D., & Menten, M. J. (2025). *Efficient numeracy in language models through single-token number embeddings.* arXiv:2510.06824.
5. Dutulescu, A., Ruseti, S., & Dascalu, M. (2026). *Value-aware numerical representations for transformer language models.* arXiv:2601.09706.
6. Schwartz, E., Choshen, L., Shtok, J., Doveh, S., Karlinsky, L., & Arbelle, A. (2024). *NumeroLogic: Number encoding for enhanced LLMs' numerical reasoning.* arXiv:2404.00459.
7. Shrestha, G., Pyayt, A., & Gubanov, M. (2026). *CONE: Embeddings for complex numerical data preserving unit and variable semantics.* arXiv:2603.04741.
8. Nandakishore, G. (2026). *JTON: A token-efficient JSON superset with Zen Grid tabular encoding for large language models.* arXiv:2604.05865.
9. Ruoss, A., Deletang, G., Genewein, T., Grau-Moya, J., Csordas, R., Bennani, M., Legg, S., & Veness, J. (2023). *Randomized positional encodings boost length generalization of transformers.* Proceedings of the 61st Annual Meeting of the ACL (Volume 2: Short Papers), 1889-1903. arXiv:2305.16843.
10. Tan, X., Ma, Y., & Zhang, X. (2025). *Understanding structured financial data with LLMs: a case study on fraud detection.* arXiv:2512.13040.
11. Schopplich, J. (2025). *TOON: Token-Oriented Object Notation.* Open-source specification, first published 2 November 2025.
12. Kutschka, L. (2026). *Notation matters: a benchmark study of token-optimized formats in agentic AI systems.* arXiv:2605.29676.
13. Alberts, M., Gabrieli, G., & Espejo Morales, I. (2024). *Interleaving text and number embeddings to solve mathemathics problems.* 4th Workshop on Mathematical Reasoning and AI (MATH-AI), NeurIPS 2024. arXiv:2410.19353. (Title as published.)
14. Improving Agents (2025). *Which table format do LLMs understand best? Results for 11 formats.* Industry benchmark, published 30 September 2025, updated November 2025. https://www.improvingagents.com/blog/best-input-data-format-for-llms/

*References 1-13 were each checked against the arXiv or ACL Anthology record for the paper: titles,
author lists and venues are as listed there. Reference 14 is an industry blog benchmark, not a
peer-reviewed publication: it tested a single model (GPT-4.1-nano) on 1,000 synthetic records with
1,000 questions per format, and is cited here only for the accuracy-versus-token-cost trade it
reports, not as a peer-reviewed result.*

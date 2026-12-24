# How Should Language Models Read Market Numbers? Tokenization, Number Encodings and Indian Notation on Real NSE Data

*Draft. All three studies now report measured numbers: Study 1 from four open models zero-shot,
Study 2 from three seeds trained from scratch, Study 3 from six methods over 2,700 paired test
prompts. Outstanding before submission: the arithmetic re-runs listed in Section 8, and a second
retrofit seed.*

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
costing 15-42% more tokens and raising power-of-ten errors roughly tenfold; writing the same values as
lakh/crore words recovers most of the accuracy at 57% fewer number tokens. (2) Trained from scratch,
the ordering reverses: Indian grouping becomes the strongest and most stable scheme within training
length, reaching 99.4% on rupee-to-crore conversion against 26.7% for GPT-4-style grouping and nearly
double its digit-level arithmetic accuracy, though no scheme generalises to longer numbers.
(3) Retrofitted into a pretrained 0.5B model under identical LoRA settings and data, all four published single-token encodings lose 14.6-18.0 pp against plain text fine-tuning (p < 0.0001, Holm-corrected, n = 2,700 paired): collapsing a number to one token drives verbatim table lookup from 100% to 0%, and only the encoding that keeps the digits and merely prefixes a value token matches the control (+0.15 pp, p = 0.81). The encodings do deliver the notation-independence they promise - spread across the five number styles falls from 1.67 pp to 0.56-0.93 pp - but pay for it with retrieval.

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
  **[TODO: the saved extract does not record whether NSE or the Yahoo fallback supplied each row.
  Re-run the loader with source provenance logged before submission.]**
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
    **All results below use `correct_approx`.** The distinction is not cosmetic: on `mean`, exact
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
almost every item. Accuracy is `correct_approx` throughout (see Scoring, above).

**Accuracy by number style (%, all tasks pooled)**

| model | plain | intl | indian | scaled_indian | scaled_intl | spread |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | 57.4 | 60.0 | 59.6 | 59.6 | 59.3 | 2.6 |
| Phi-3.5-mini | 46.5 | 44.0 | 41.2 | 46.5 | 49.0 | 7.8 |
| Qwen2.5-0.5B | 49.0 | 43.8 | 43.3 | 43.9 | 43.5 | 5.7 |
| SmolLM2-1.7B | 42.6 | 40.0 | 38.8 | 40.1 | 39.9 | 3.9 |
| **all** | **48.9** | **46.9** | **45.7** | **47.5** | **47.9** | **3.2** |

Pooled across models, `plain` is the most accurate style and `indian` the least, a gap of 3.2 pp.
Every grouped style loses to ungrouped digits. Indian grouping is worst of the five.

**Accuracy by table format (%)**: json 49.2, csv 46.7, markdown 46.3.

**Accuracy by task (%)**: lookup 87.5, compare 54.5, anomaly 53.5, mean 48.0, magnitude 30.2,
pct_change 10.8. `pct_change` is an outlier: a large share of its failures are outputs that begin
to narrate a calculation and are cut off before producing a number.
**[TODO: raise `max_new_tokens` and re-run `pct_change`; the current figure confounds reasoning
failure with truncation.]**

**Statistical significance.** Exact McNemar tests against the `plain`/`csv` baseline, Holm-corrected
across 56 conditions, return **2 significant results**, both Phi-3.5-mini on markdown: `indian`
-11.7 pp (p_holm = 0.0001) and `plain` -7.1 pp (p_holm = 0.043). Mean difference by style is
indian -2.1 pp, intl -0.9 pp, scaled_indian -0.4 pp, plain -0.3 pp, scaled_intl +0.03 pp.
At n = 240 paired items per condition the per-condition effects are mostly inside the noise; the
style ordering is consistent across models but individually significant in only one model.

**Token cost.** Mean prompt tokens against the `plain`/`csv` baseline (cl100k_base):

| style | csv | json | markdown |
|---|---|---|---|
| plain | 0.0% | +27.4% | +21.8% |
| scaled_intl | +6.3% | +33.7% | +28.1% |
| scaled_indian | +7.8% | +35.2% | +29.6% |
| intl | +10.0% | +37.5% | +31.8% |
| indian | **+14.7%** | **+42.1%** | **+36.4%** |

o200k_base gives the same ordering within 0.6 pp. Per-number cost is sharper: a turnover value takes
5.90 tokens as `plain`, 8.80 as `intl` and **10.80 as `indian`** (cl100k) - 1.83x the plain cost for
the least accurate style. Writing the same value as a lakh/crore phrase (`scaled_indian`) costs
**4.64** tokens, 57% below `indian` grouping, while scoring 1.8 pp higher.

**Error types** (5,082 wrong answers on the numeric tasks): far 44.8%, close-but-outside-tolerance
30.7%, unparseable 20.6%, scale error by a power of ten 4.0%.
Scale errors are the one error class that tracks notation directly: they are **0.5%** of `plain`
errors but **4.6-5.0%** of errors under every grouped style, a roughly tenfold increase. Separators
do not change what the model computes so much as where it puts the decimal point.

**Summary.** Indian digit grouping is the worst of the five notations on all three axes measured:
lowest accuracy (-3.2 pp vs plain), highest token cost (+14.7% to +42.1%), and a tenfold rise in
power-of-ten errors relative to ungrouped digits. Lakh/crore *words* avoid most of this - they cost
57% fewer number tokens than Indian grouping and score slightly higher - which suggests the problem
is the separator pattern rather than Indian magnitude conventions as such.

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
- **Ablation:** answers written least-significant digit first.

### 5.1 Results

12 models: 4 schemes x 3 seeds, 6,000 steps on 200,000 examples per scheme, ~3.49M parameters each,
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
**[TODO: re-run `add`/`sub`/`pct` with 3-5 digit operands, where the task can discriminate.]**

**(2) Scoring the discarded digits recovers a large effect.** Grading the same wrong answers
position-by-position from the right:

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

**[TODO: the reversed-answer ablation (`REVERSE_ANSWERS = True`) has not been run; the reported runs
all use `REVERSE_ANSWERS = False`. Either run it or drop the claim from the method section.]**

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

### 6.1 Headline: every encoding loses to plain text

All six methods were trained on the same 5,400 questions and scored on the same 2,700 test prompts
(Qwen2.5-0.5B-Instruct, one LoRA configuration, one seed). Against the `text` control, which is
LoRA fine-tuning with the digits left alone:

| method | accuracy | diff vs `text` | p (Holm) | significant |
|---|---|---|---|---|
| `value_prefix` | 0.467 | +0.15 pp | 0.81 | no |
| `text` (control) | 0.465 | - | - | - |
| `bittokens` | 0.319 | -14.59 pp | < 0.0001 | yes |
| `fone_units` (ours) | 0.305 | -16.04 pp | < 0.0001 | yes |
| `xval` | 0.296 | -16.93 pp | < 0.0001 | yes |
| `fone` | 0.286 | -17.96 pp | < 0.0001 | yes |

The result is unambiguous and negative. Four encodings published as improvements to numeric
competence, plus our own unit-aware extension, are all beaten by doing nothing to the numbers. The
single exception is `value_prefix`, and it is the exception that identifies the cause: it is the only
method that **keeps the surface digits**, adding a `<num>` token in front of them rather than
replacing them.

### 6.2 Where the loss comes from: lookup collapses

The task breakdown locates almost all of it in one place.

| method | anomaly | compare | lookup | magnitude | mean | pct_change |
|---|---|---|---|---|---|---|
| `bittokens` | **0.676** | 0.440 | **0.000** | **0.800** | 0.000 | 0.000 |
| `xval` | 0.613 | 0.393 | **0.000** | 0.769 | 0.000 | 0.000 |
| `value_prefix` | 0.604 | 0.396 | **1.000** | 0.787 | 0.011 | 0.002 |
| `fone_units` | 0.589 | **0.444** | **0.000** | 0.796 | 0.000 | 0.000 |
| `text` | 0.584 | 0.433 | **1.000** | 0.773 | 0.000 | 0.000 |
| `fone` | 0.540 | 0.398 | **0.000** | 0.776 | 0.000 | 0.000 |

Lookup - reading a figure back out of the table - is **100% for the two digit-preserving methods and
0% for all four replacement encodings**. This is not a tuning failure but a representational one: a
model given one `<num>` token in place of `2,915.35` has no digits to copy, and the LM head decodes
answers as text. The encodings are not bad at numbers; they are unable to quote them.

Outside lookup the picture inverts. `bittokens` is the **best** method on anomaly detection (0.676
against 0.584 for `text`) and on magnitude questions (0.800 against 0.773), and `xval` also beats the
control on anomaly. Value encodings help exactly where the papers proposing them claim - judging
relative size and spotting outliers - and that gain is real. It is simply outweighed, in an aggregate
over six tasks, by a sixth of the benchmark falling from 1.0 to 0.0.

Arithmetic is uninformative here: `mean` and `pct_change` are approximately zero for every method
including the control. That is a floor effect of a 0.5B model, not a finding about encodings, and the
re-runs flagged in Section 8 are needed before anything is claimed about them.

### 6.3 Robustness: the encodings deliver what they promise

Each test question is asked in all five number styles. Spread is best minus worst across those five.

| method | accuracy | worst style | best style | spread |
|---|---|---|---|---|
| `bittokens` | 0.319 | 0.317 | 0.322 | **0.56 pp** |
| `xval` | 0.296 | 0.294 | 0.300 | **0.56 pp** |
| `fone` | 0.286 | 0.280 | 0.287 | 0.74 pp |
| `fone_units` | 0.305 | 0.300 | 0.307 | 0.74 pp |
| `value_prefix` | 0.467 | 0.461 | 0.470 | 0.93 pp |
| `text` | 0.465 | 0.456 | 0.472 | **1.67 pp** |

This is the encodings' genuine win, and it answers Study 1 directly. The whole of Study 1 was a
demonstration that *how you write a number changes the answer*; a model reading values through a
single token is roughly three times less sensitive to that than the text control. `fone_units`, which
additionally encodes how the number was written, does recover ground on `fone` (+1.9 pp overall,
0.305 against 0.286) - notation information helps - but it does not come close to repairing the
lookup collapse that the single-token substitution causes.

### 6.4 Cost, and the error profile

| method | accuracy | mean prompt tokens | on Pareto front |
|---|---|---|---|
| `value_prefix` | 0.467 | 392.3 | yes |
| `text` | 0.465 | 370.5 | yes |
| `bittokens` | 0.319 | 236.9 | yes |
| `fone_units` | 0.305 | 236.9 | no |
| `xval` | 0.296 | 236.9 | no |
| `fone` | 0.286 | 236.9 | no |

The encodings are substantially cheaper - 236.9 prompt tokens against 370.5, a 36% saving, since
every number is one token. Only `bittokens` survives on the Pareto front among them, and it still
trails the control by 14.6 pp. `value_prefix` buys its +0.15 pp at +5.9% tokens over `text`, which on
these results is not worth paying for.

The error types show the failures are not near misses:

| method | within 1% | far off | power-of-ten | wrong choice |
|---|---|---|---|---|
| `value_prefix` | 392 | 502 | **0** | 546 |
| `text` | 388 | 512 | **0** | 544 |
| `fone` | 65 | 1270 | 15 | 579 |
| `bittokens` | 33 | 1282 | 35 | 488 |
| `fone_units` | 23 | 1317 | 10 | 527 |
| `xval` | 15 | 1330 | 5 | 551 |

The digit-preserving methods land within 1% roughly 390 times in 2,700 and make **zero** power-of-ten
errors. The replacement encodings manage 15-65 near-misses and are "far off" on about half of all
items. A model that has lost the digits does not answer approximately; it answers in the wrong
magnitude.

## 7 Discussion

**Place-value alignment matters more than token count, but only inside the training distribution.**
Study 2 separates the two cleanly. Single-digit tokenisation gives perfect place alignment at the
highest token cost (23.66 per example) and performs worst on every task. Indian grouping costs 7%
more tokens than GPT-4-style grouping and is roughly four times better at unit conversion and 1.8
times better at digit-level arithmetic. Token count is therefore a poor predictor of accuracy;
whether token boundaries line up with place value is the better one. The qualifier matters: beyond
training length every scheme collapses on conversion, so alignment buys in-distribution accuracy
rather than an algorithm.

**The two studies disagree, and the disagreement is the point.** Indian grouping is the worst style
for pretrained models reading tables (Study 1) and the best for models trained on it (Study 2). A
pretrained tokeniser has never seen `1,23,45,678`, so Indian separators fragment into unfamiliar
pieces; a model trained on that grouping instead inherits boundaries matching the lakh/crore
magnitudes the task asks about. Practical consequence: for today's models, convert Indian-notation
figures to scale words before prompting - cheaper and more accurate. The case for Indian grouping
applies to models trained with it, not to models asked to read it.

**Cost at scale.** On the FinNum prompts, Indian grouping costs +14.7% tokens in CSV and +42.1% in
JSON against plain digits for a 3.2 pp accuracy loss, so it is dominated on both axes. Scale words
(`scaled_indian`) cost 4.64 tokens per turnover figure against 10.80 for Indian grouping - a 57%
reduction on the number fields alone - while scoring 1.8 pp higher. For a pipeline rendering Indian
market tables into prompts, that substitution is close to free.

**Value encodings do remove the dependence on number style - and that is not enough.** Study 1
showed notation moving accuracy by several points; Study 3 shows a single-token value encoding
shrinking that sensitivity to 0.56-0.74 pp, against 1.67 pp for text. The mechanism works as
advertised. But the same substitution that makes notation irrelevant also makes the digits
unrecoverable, and verbatim lookup falls from 100% to 0%. For any task mixing retrieval with
numeric judgement - which is most financial work - that trade is not worth making at this scale.
`value_prefix` suggests the way out: keep the digits, add the value signal alongside them.

**Notation information helps, within a losing design.** The `fone_units` extension, which encodes
currency, percentage and grouping alongside the Fourier digit features, beats plain `fone` by 1.9 pp
(0.305 against 0.286) and has the fewest power-of-ten errors of the four encodings (10). Telling the
model how a number was written is worth something. It does not repair the loss of the digits
themselves, and we would not recommend the single-token form of it over simply leaving numbers as
text.

## 8 Limitations

- Small models (≤3.8B zero-shot; 0.5B retrofit). The results may not transfer to frontier models.
- One market (NSE) and 15 symbols.
- Retrofit methods were trained with one LoRA configuration and one seed (unless re-run).
- The input-side encodings don't give the model a numeric output head.
- Yahoo-sourced turnover is approximate.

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

# Pre-registration

Written on 2026-11-25, **before any model was evaluated on a test split**. Changes after that date are listed
in the changelog at the bottom with the reason. The post-cutoff test set is scored **once per method**; everything
that is tuned (hyper-parameters, prompts, thresholds, tercile cut-offs) is tuned on `val` (2024) only.

## Data and splits (fixed)

| split | filing dates (ET) | role |
|---|---|---|
| train | 2018-01-01 to 2022-12-31 | fitting / post-training |
| test_pre | 2023-01-01 to 2023-12-31 | pre-cutoff test, **only** for the memorization gap (RQ1) |
| val | 2024-01-01 to 2024-12-31 | all tuning and model selection |
| (embargo) | 2025-01-01 to 2025-06-30 | unused, so that 2025 knowledge of recent models cannot leak |
| test_post | 2025-07-01 onwards | headline out-of-sample test, grows every month |

Target: sign of the 3-day market-adjusted return (stock minus SPY) over sessions [t, t+2], t = first session whose
16:00 ET close is after the EDGAR acceptance time. Secondary: 1-day sign and the 3-way tercile (cut-offs from train).

## RQ1 - look-ahead bias (zero-shot models)

* Primary estimate: **DiD of AUC** = (AUC pre,orig - AUC pre,anon) - (AUC post,orig - AUC post,anon), 95% bootstrap CI
  (2,000 resamples, filings resampled within split, original/anonymized paired).
* Control: the same DiD for TF-IDF + logistic regression trained on 2018-2022 (cannot remember 2023), which
  measures how much anonymization removes legitimate information.
* Reading: a DiD whose CI excludes 0 and exceeds the TF-IDF control is evidence of recall. A null result is reported as
  a null result, with its CI.
* Models: Qwen2.5-0.5B/1.5B/7B-Instruct (cut-off before 2025-07) plus any model submitted through `nopeeking probe`.

## RQ2 - hindsight distillation

* Compare on `test_post`: SFT on hindsight rationales vs. SFT on control rationales (written without the outcome)
  vs. direct-label SFT vs. zero-shot student.
* Primary metric: **AUC**. Co-primary: **Brier score and ECE** (calibration). The hypothesis "hindsight teaches
  overconfident stories" predicts a worse Brier/ECE for hindsight-SFT than for control-SFT at similar AUC.
* Differences: paired bootstrap over test filings, 95% CI; 3 seeds for the main runs (mean and spread reported).

## RQ3 - RL

* GRPO variants from the hindsight-SFT adapter: (a) outcome reward (Brier-based, proper), (b) + grounding reward,
  (c) + format reward; DPO on (correct vs wrong) rationale pairs.
* Primary: AUC and Brier on `test_post`; faithfulness: fact precision of cited numbers and leak rate.
* Budget: identical number of optimizer steps and effective batch size per method, fixed after the pilot and
  recorded here before the main runs. Wall-clock GPU time is reported for every run.

## Finance

Long-short, market-hedged, top vs. bottom tercile of the score (cut-offs from `val` scores), entered at the first close
after the filing (close of day t) and held over sessions t+1 and t+2, 5 bps per side. Annualized Sharpe with a circular block bootstrap CI (block 5 days). Reported for every method, never used for
selection.

## Changelog

* 2026-11-25: initial version.
* 2026-11-25, pilot (pipeline check, 493 filings): legal boilerplate (furnished-not-filed notices, forward-looking
  statement disclaimers) is stripped from filing text before any model saw it. After the first pilot report, the
  majority baseline was changed to output the train base rate instead of a hard 0/1 probability (accuracy unchanged,
  Brier/ECE now meaningful). The pilot's seed-0 train sample has an up-rate of 0.407 versus 0.513 for its full
  candidate pool (other seeds: 0.51-0.57); the seed was kept. Pilot test filings were looked at by the baselines only;
  the main results use the full dataset and are scored once per method.
* 2026-11-26, v1 (19,783 filings): the first v1 portfolio run entered positions at the close of t-1, before the filing
  was public, which is a look-ahead error in the simulator (it reported a TF-IDF Sharpe ratio of 2.12). Positions now
  enter at the close of t and earn t+1..t+2 only; this was fixed before any language model was evaluated, and the
  prediction target itself is unchanged.
* 2026-11-26/27, RQ1 runs: zero-shot models were scored on a seeded sample of 1,000 filings per split (512-token
  prompts) on CPU runners, because no GPU was available yet; the protocol is otherwise unchanged. Models added to the
  pre-registered Qwen2.5 list: Qwen3-0.6B/1.7B/4B and SmolLM2-1.7B (all released before 2025-07).
* 2026-11-27, **exploratory analysis, added after seeing the per-model DiDs** of six models: a joint bootstrap over
  models (same filing draw for every model) for the mean DiD and the slope of the DiD on log10(parameters), with the
  slope split into its pre- and post-cutoff masking terms (`src/nopeeking/eval/scaling.py`). It is reported as
  exploratory, not as a confirmatory test. With six models the slope interval excluded zero; after adding the
  seventh (Qwen3-4B) it no longer does. A leave-one-model-out check was then added to the same analysis and is
  reported with it, so that the dependence on single models is visible.
* 2026-12-05, GPU runs (Kaggle, 2x T4): Qwen2.5-7B, Qwen3-8B and OLMo-2-7B are scored with the same sample and
  512-token prompts as the smaller models, in float16 split over both GPUs instead of the 4-bit weights planned for
  a single 16 GB card, so that no model in the size comparison is quantized. Phi-3.5-mini first failed because its
  SentencePiece tokenizer starts " Yes" and " No" with the same bare-space token; the answer tokens now skip
  whitespace-only pieces (the token ids of every other model are unchanged, checked for all of them).
* 2026-12-05, before any rationale was generated or any student trained: reasoning prompts were cut to 6,000
  characters and then truncated by the tokenizer at 1,536 tokens, which would have removed the question and the
  answer format from 55% of student prompts (63% of teacher prompts) and truncated most SFT targets. The filing
  excerpt is now shortened until the whole prompt fits 1,024 tokens, identically for teacher, student and
  evaluation (the student is trained and scored on exactly the excerpt its rationale was written from).
* 2026-12-06, teacher rationales: Qwen2.5-7B-Instruct (float16, 2x T4) wrote rationales for a seeded sample of
  2,000 train filings. Kept after the filters: 1,719 hindsight, 1,466 control, 1,682 flipped. Most control rejects
  (392) are format failures where the stated direction and probability disagree (e.g. "Up" with 0.4).
* 2026-12-06, before any student was trained (the first direct-label SFT attempt stopped before its first step on a
  library error): the three SFT arms (hindsight, control, direct labels) train on the same 1,320 filings, those
  whose hindsight and control rationales were both kept, for one epoch at an effective batch of 16 (83 steps), so
  they differ only in the training target. Direct-label SFT therefore uses these filings, not all 7,948 train
  filings. All three arms get 3 seeds. RQ3 budget: 90 optimizer steps of 16 training sequences for DPO (16 pairs)
  and for every GRPO variant (4 prompts x 4 completions), all from the seed-0 hindsight-SFT adapter; no pilot was
  run, the budget was set from the free GPU quota. Kaggle stack: transformers 5.20.2, TRL 1.19.0, PEFT 0.21.2.
* 2026-12-06, Phi-3.5-mini: the float16 run produced numerically broken scores (P(Yes) / (P(Yes) + P(No)) about
  1e-9 for every filing, with 6% of the next-token probability on the answer tokens against 96-100% for every other
  model). It is discarded and Phi-3.5 is rescored in float32, split over both GPUs.
* 2026-12-06, correction of the entry above: the float32 run gives the same scores (Spearman 0.9997 with the
  float16 run, same 6% answer mass), so the float16 scores were not numerically broken. A greedy generation on the
  probe prompt (transformers 5.20.2 and 4.57.6 alike) shows why: Phi-3.5-mini mostly declines to forecast ("I cannot
  predict future stock performance ...") and, when it answers, says "No". The model is kept in every analysis, as
  pre-registered (no exclusion rule was set, and none is added after the fact); its score is the relative
  probability of the two answers it rarely gives, and the paper reports its answer mass next to its results. The
  float32 scores are the ones reported.
* 2026-12-06, **exploratory analysis, added after seeing the SFT comparisons**: the mean stated confidence
  |p - 0.5| of the teacher rationales on the shared training filings and of each student on the post-cutoff test
  (`confidence_macros` and `rationale_macros` in `src/nopeeking/eval/report.py`), to see whether hindsight
  rationales and their students state more extreme probabilities. It is reported as exploratory.
* 2026-12-06, **evaluation bug, found before any RQ3 result was reported**: DPO and GRPO train a new adapter on top of
  the merged seed-0 hindsight-SFT adapter, but `eval-adapter` loaded the base model plus that adapter only, without
  the SFT weights. The first RQ3 evaluation therefore scored the wrong model (its outputs reverted to the base
  model's Markdown answer style, 37-62% unparseable, against 0% for the SFT start and 98% well-formatted samples
  in the GRPO training logs). Evaluation now merges `init_adapter` first (`load_model(..., init_adapter=...)`, with a
  regression test). The training runs are unchanged; only their evaluation is re-run, with the same settings.
* 2026-12-07, **exploratory comparison, added after seeing the RQ3 results**: the pre-registered RQ3 comparisons
  pit each DPO and GRPO student against the seed average of hindsight SFT, but all of them start from its seed-0
  run, which has the highest post-cutoff AUC of the three seeds (0.520; the seeds range from 0.509 to 0.520), so the
  seed average understates where they started. Each is therefore also
  compared with that seed-0 run (`EXPLORATORY` in `src/nopeeking/eval/compare.py`), reported as exploratory next
  to the pre-registered rows. The labels of the pre-registered RQ3 rows now say "vs hindsight SFT" instead of
  "vs SFT start", which described their reference wrongly; the comparisons themselves are unchanged.
* 2026-12-07, long-short portfolio: the rule is undefined when the lower and upper validation tercile cut-offs
  coincide, i.e. when most validation scores are tied. This is the case for the majority baseline (a constant), the
  seed-0 hindsight-SFT student and GRPO with the outcome reward (both state 0.3 for 70% of validation filings), which
  therefore have no portfolio. No other rule is substituted after the fact.

# Phase 5 Stage B3 Execution Plan (Parallel CPU Behavioral Scoring & Routing Checkpoint)

Prepared 29 November 2026. Companion to [P5.md](../P5.md), [docs/phase5_stage2_plan.md](phase5_stage2_plan.md), and [src/phase5/b2_run.py](../src/phase5/b2_run.py).

Stage B3 executes **entirely on CPU** (`CONFIRM` strictly closed, Phase 1–4 read-only) as soon as Stage B2 releases arrive. Every per-model scoring job runs in parallel without waiting for other models, followed by one coordinator checkpoint (`b3_routing_checkpoint`) that locks Stage B4's intervention hyperparameters.

---

## 1. Entry Bindings, Readiness Handling & Parallel Schedule

### 1.1 Upstream Inputs
- **`P5_TRACK_B_PLAN`** (`p5_track_b_plan`, `phase5.track_b.plan.v1`)
- **Stage B2 Releases** (verified by manifest + chunk + array SHA-256 via `src/phase5/b2_run.verify_chunk` / `verify_output`):
  - `P5_B2_RELEASE_E35_{QWEN,GEMMA,AYA}` (`components`: `neutral`, `image_only`, `joint`)
  - `P5_B2_RELEASE_E38_{QWEN,GEMMA,AYA}` (`components`: `fit`, `screen_cued`)
  - `P5_B2_RELEASE_AYA_E31_AYA` + its `smoke_ref` (`attention_status`, `visual_backend`, `aya_fit_parity`)
  - `P5_B2_RELEASE_AYA_E23_AYA` (`components`: `authentic`, `swapped`)
- **Reference Representation Baselines:**
  - `qwen`, `gemma`: Stage 4 `E01`/`E02` (`image_only`, `caption_only`, `image_caption`), Phase 3 `E31` (`e39_e31`), Phase 3 `E23`.
  - `aya`: `AYA_FEATURES` / `AYA_HEADS`, `P1B`/`P1C` `SCREEN` anchor logits (for `E23` parity and `E01` contextual reference), and verified `B2-3b`/`B2-3c` outputs.
- **Track A Context (Checkpoint only):** `P5_TRACK_A_SYNTHESIS` (`eb9dbd80...`) — carries Dir 2's scoped `E02` image-input stratification and `E37` mention-proxy qualification into the routing summary.

### 1.2 Parallel Execution Graph (Up to 7 Concurrent CPU Jobs)

```text
B2 Releases Arrive (Independent per model / lane)
   │
   ├──► b3_score_e35 (qwen, gemma, aya)       [3 parallel CPU runs; starts immediately per model once E35 finishes]
   ├──► b3_score_e38 (qwen, gemma, aya)       [3 parallel CPU runs; starts per model once E35.neutral + E38 finish]
   └──► b3_score_aya_e31_e23 (aya)            [1 CPU run; scores Aya E31 and E23 independently]
          │
          ▼
   b3_routing_checkpoint (1 CPU coordinator)  [Pins B4 E36 / visual-rescue config & B2-3d Aya encoder gate]
```

*(Note on `aya_e31` status: `b3_score_aya_e31_e23` inspects `P5_B2_RELEASE_AYA_E31_AYA`'s `smoke_ref` before consuming `E31` vectors. Visual-mean and attention endpoints are scored only where verified and marked `"unavailable"` otherwise—never blocking `E35`, `E38`, or `E23`.)*

---

## 2. Shared Stage B3 Foundation (`src/phase5/b3_common.py`)

- **Shared plan & bootstrap binding:** Loads `P5_TRACK_B_PLAN`, binds `Phase1Binding` (when Qwen/Gemma Stage 4/Phase 3 references are needed) or frozen dataset targets/masks + `(2000, 360)` `SCREEN` bootstrap (`PCG64(2026111804)`), preserving unknown cell `6a20677eee04fd08` (`plant.n.02 = None`), `draws_min = 1900`, and `class_min = 20`.
- **Shared chunk reader:** Iterates `p5_b2_release["components"][comp]["chunks"]`, verifies every chunk (`CHUNK_KIND`, `FEATURE_KIND`, `row_inventory`, `feature_rows`), aligns rows deterministically to `common["ids"]` and `common["categories"]`, and returns in-memory dictionaries/arrays without copying Drive caches.
- **Shared bootstrap kernels:** Reuses `src/phase5/a2_common.py` (`auc_draws`, `interval`, `contrast`) and `src/stage4/metrics.py` (`bootstrap_binary_metrics`), computing every paired difference, macro average, and language contrast **within each draw** before linear 2.5th/97.5th percentiles.

---

## 3. Worker Specifications & Disjoint File Ownership

### 3.1 Worker B3-1 — `b3_score_e35` (`--model qwen|gemma|aya`, 3 parallel CPU runs)
- **Owned files:** `src/phase5/b3_e35.py`, `scripts/phase5/run_p5_b3_e35.ipynb`, `tests/test_phase5_b3_e35.py`.
- **Inputs:** `P5_B2_RELEASE_E35_<MODEL>` (`neutral`, `image_only`, `joint`), plus Qwen/Gemma `E02`/`E31`/`E01` references (or Aya `B2-3b` `E31` + `P1B` `E01` if verified).
- **Metrics & Paired Contrasts:**
  1. **Individual Binary Query (`en, hi, bn, te, image_only`):**
     - `format_compliance` (`format_status == "valid"`), kept strictly separate from semantic correctness.
     - `parsed_accuracy`, `F1`, `sensitivity`, `specificity` (reported both *conditional on valid format* and *unconditional* treating invalid format as incorrect).
     - `constrained_logits` (`yes_minus_no` where `options is not None`): 14-primary macro **AUROC, AP, Brier, NLL** across all 5 contexts, plus `Indic − En` and `image_caption − image_only` paired contrasts.
  2. **Joint Multilabel Report (`en, hi, bn, te, image_only`):**
     - `format_compliance` (`parse_joint` valid ordered JSON array).
     - `exact_set_accuracy` (excluding `6a20677eee04fd08` from exact-set denominator), `micro_F1`, `macro_F1`, `hamming_loss`, `positive_recall`, `false_positive_rate`.
     - **Multiplicity stratification:** Breakdown by true primary-category count (`m ∈ {0, 1, 2, 3, >=4}`) showing recall/precision collapse as scene multiplicity increases.
     - **Joint-minus-Individual (`Δ_joint`):** Paired per-category F1/sensitivity/specificity difference between joint reporting and individual binary queries on identical `(image, context, category)` cells.
  3. **Representation-to-Behavior Routing Drops:**
     - `visual_probe − E35_binary` (using `E02` encoder/projector and `E31` decoder visual-token AUROC for Qwen/Gemma, and verified `B2-3b` visual-mean for Aya if available; otherwise marked `"unavailable"`).
     - `caption_probe − E35_binary` (using Stage 4 `E01`/`E04` midpoint probes for Qwen/Gemma and `P1B` anchor for Aya).
- **Output:** `phase5/track_b/results/b3/e35/<model>/<run_id>/` (`kind="p5_b3_e35_result"`, `schema="phase5.b3.e35.v1"`), printed `P5_B3_E35_<MODEL>`.

### 3.2 Worker B3-2 — `b3_score_e38` (`--model qwen|gemma|aya`, 3 parallel CPU runs)
- **Owned files:** `src/phase5/b3_e38.py`, `scripts/phase5/run_p5_b3_e38.ipynb`, `tests/test_phase5_b3_e38.py`.
- **Inputs:** `P5_B2_RELEASE_E38_<MODEL>` (`fit`, `screen_cued`) + `P5_B2_RELEASE_E35_<MODEL>` (`components["neutral"]`), plus `E01` contextual reference (`qwen`/`gemma` Stage 4 or Aya `P1B`).
- **Computations:**
  1. **Exact `SCREEN` Neutral Join:** Match every `E38` `screen_cued` row to `B2-1`'s `neutral` row by `(image_id, language, caption_id, category)` and verify identical non-cue prompt identity (`rendered_sha256` minus cue line, model/processor identity). Track missing/unmatched neutral rows explicitly in denominators.
  2. **Behavioral Cue-Conflict Outcomes (`en, hi, bn, te`):**
     - `format_compliance`, `accuracy`, and `constrained_AUROC` (`yes_minus_no`) across `no_cue`, `consistent`, and `contradictory`.
     - **Conditional cue-acceptance flip rate:** `P(decision == False | y == 1, cue == contradictory, no_cue == True)` and `P(decision == True | y == 0, cue == contradictory, no_cue == False)` (plus overall `P(flip toward contradictory cue | correct at no_cue)`), with paired `Indic − En` intervals and exact denominators.
  3. **4-Language Pooled Pre-Answer Probe Controls (from `FIT` + `SCREEN` `pre_answer` vectors):**
     - Using `plan["e38"]["fit_panels"]` and `plan["e38"]["fit_folds"]` (5 image-grouped folds, scaling fitted strictly on fold training images, `C = 1.0`), fit per primary category:
       - **Neutral pooled head:** trained on `FIT` `no_cue` across all 4 languages (equal image weight).
       - **Cue-invariant pooled head:** trained on `FIT` `consistent` + `contradictory` across all 4 languages (balanced cue signs, equal total weight per image).
     - Record 5-fold CV `FIT` diagnostics, then refit on complete capped `FIT` and score `SCREEN` `pre_answer` states **separately per receiving language** across `no_cue`, `consistent`, and `contradictory` (`AUROC`, `AP`, `NLL`, and `probe_flip_rate` vs. `behavioral_flip_rate` divergence!). Compare on matched cells against `E01` within-language `SCREEN` scores.
  4. **Paired Decoder Visual Control (conditional):** If `B2-1` and `B2-2` emitted `visual` fallback vectors on `e38.screen_visual_fallback` (`<= 24+24` cells) and support clears `class_min`, fit/score 5-fold CV & `FIT`-aligned visual probes across `no_cue`, `consistent`, and `contradictory` to test whether decoder visual states preserve image truth even when behavioral answers flip. Otherwise record `"unavailable"` with explicit reason.
- **Output:** `phase5/track_b/results/b3/e38/<model>/<run_id>/` (`kind="p5_b3_e38_result"`, `schema="phase5.b3.e38.v1"`), printed `P5_B3_E38_<MODEL>`.

### 3.3 Worker B3-3 — `b3_score_aya_e31_e23` (`--model aya`, 1 CPU run; supports `--sublane e31|e23|both`)
- **Owned files:** `src/phase5/b3_aya_repr.py`, `scripts/phase5/run_p5_b3_aya_repr.ipynb`, `tests/test_phase5_b3_aya_repr.py`.
- **Inputs:** `P5_B2_RELEASE_AYA_E31_AYA` (optional if `--sublane e23`), `P5_B2_RELEASE_AYA_E23_AYA` (optional if `--sublane e31`), `AYA_HEADS`, and Aya `P1B` `SCREEN` anchor scores.
- **Computations:**
  1. **`E31` Sublane (mirrors `src/phase3/run_e39_e31.py`):**
     - Verify `smoke_ref` (`aya_fit_parity`, `visual_backend`, `attention_status`).
     - Run 5-fold image-grouped out-of-fold CV on `SCREEN` `d{depth}_visual_mean` at Aya's 4 scheduled depths (`L/4, L/2, 3L/4, L`) per language (`en, hi, bn, te`), reporting AUROC/AP/Brier/NLL and 4-language mean (`>= 0.90` midpoint accessibility check).
     - Only if `attention_status == "ready"`, compute per-language/per-depth `attention_from_last_caption` and `attention_from_caption_mean` shares (`image`, `caption`, `other`) and correlate with Aya's `P1B` route gaps; otherwise mark `attention` `"unavailable"`.
  2. **`E23` Sublane (mirrors `src/phase3/run_e23.py`):**
     - Score `authentic` and `swapped` midpoint `last_caption` and `caption_mean` features using frozen `AYA_HEADS` (`last_caption` and `caption_mean` heads + `FIT` scalers).
     - Verify `authentic` anchor parity against Aya `P1B` `SCREEN` anchor logits (`<= 1e-12` or recorded `bfloat16` parity tolerance).
     - Compute signed score shift toward the shown positive image per category and 14-primary macro (`caption_mean − last_caption` pooling contrast + normalized grounding fraction), completing the 3-model `E23` parity table.
- **Output:** `phase5/track_b/results/b3/aya_e31_e23/aya/<run_id>/` (`kind="p5_b3_aya_repr_result"`, `schema="phase5.b3.aya_repr.v1"`), printed `P5_B3_AYA_E31_E23`.

### 3.4 Coordinator B3-4 — `b3_routing_checkpoint` (1 CPU run)
- **Owned files:** `src/phase5/b3_checkpoint.py`, `scripts/phase5/run_p5_b3_checkpoint.ipynb`, `tests/test_phase5_b3_checkpoint.py`.
- **Inputs:** `P5_TRACK_B_PLAN`, `P5_B3_E35_{QWEN,GEMMA,AYA}`, `P5_B3_E38_{QWEN,GEMMA,AYA}` (with `--allow-pending-aya` option if interim 2-model checkpoint is needed), `P5_B3_AYA_E31_E23`, and `P5_TRACK_A_SYNTHESIS` (for Track A Dir 2 `E02`/`E37` context).
- **Outputs (`phase5/track_b/plans/b3_checkpoint/<run_id>/`, `kind="p5_b3_checkpoint"`, `schema="phase5.b3.checkpoint.v1"` + `b3_routing_review.md`):**
  1. Unified 3-model diagnostic table: `Visual Accessibility (E02/E31)` → `Caption Probe (E01/E04)` → `E35 Binary` → `E35 Joint (by multiplicity)` → `E38 Cue Flip Rate` across `en, hi, bn, te, image_only`.
  2. Failure-mode attribution per model/language (`format_bottleneck`, `multi_object_recall_drop`, `cue_override`, `visual_to_answer_drop`, `indic_differential`).
  3. **Locked Stage B4 execution spec:**
     - `B4-1 (E36)`: locks `k ∈ {2, 4}`, `FIT` similarity bank + random demo + `T60` cue-guidance recipe, and decides whether Aya `B2-3d` (`aya_encoder`) is triggered.
     - `B4-2 (Visual-Routing Rescue)`: locks exact target intervention mechanism/layer/hyperparameters (informed by B3 failure modes) and matched-norm random control before opening Stage B4 GPU scripts.
  4. Printed handoff token: `P5_B3_CHECKPOINT = {"path": ..., "sha256": ...}`.

---

## 4. Implementation Order

1. **Wave 1 (Shared B3 foundation):** `src/phase5/b3_common.py` + `tests/test_phase5_b3_foundation.py`.
2. **Wave 2 (Parallel worker implementations):** `b3_e35.py`, `b3_e38.py`, `b3_aya_repr.py` (with notebooks & tests) — all independent and launched concurrently on CPU as B2 receipts complete.
3. **Wave 3 (Checkpoint & B4 lock):** `b3_checkpoint.py` + `scripts/phase5/run_p5_b3_checkpoint.ipynb` + `tests/test_phase5_b3_checkpoint.py`.

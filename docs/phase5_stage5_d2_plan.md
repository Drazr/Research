# Phase 5 Stage D2 Execution Plan (Layer-Wise Override Localization & Modality-Ordering Defense)

Prepared 1 December 2026. Companion to [P5.md §Track D](../P5.md#track-d--end-to-end-causal-rescue-localization--confirmation-pipeline), [docs/phase5_stage5_d1_plan.md](phase5_stage5_d1_plan.md), [src/phase5/b2_adapter.py](../src/phase5/b2_adapter.py), and [src/phase5/b3_e38.py](../src/phase5/b3_e38.py).

The active Stage D2 run uses **D2-A localization on L4 for Qwen, Gemma, and Aya in parallel**. Start each model’s CPU localization scorer as soon as its GPU run finishes. Run one CPU checkpoint after all three scores are ready. D2-B is closed because Aya and Gemma reported `unsupported_by_template`. Keep an already-completed Qwen ordering score as descriptive evidence only. D3 uses the canonical image-first prompt. `CONFIRM` remains closed, earlier phases remain read-only, and probe fitting uses zero `SCREEN` data. The D2-B design below records the original protocol.

---

## 1. Upstream Bindings & Parallel Execution Graph

### 1.1 Explicit Upstream Inputs
- **`P5_TRACK_B_PLAN`** (loaded via D1's `P5.md`-edit-safe `d1_common` loader; verifies frozen `source_sha256`, `prompt_contract["digest"]`, `e38.fit_panels`, `e38.screen_visual_fallback`, and `common` dataset/bootstrap bindings).
- **`P5_D1_AUDIT`** (`phase5.d1.audit.v1`) and **`P5_D1_RESCUE_SPEC_{QWEN,GEMMA,AYA}`** (for midpoint parity verification).
- **`P5_B2_RELEASE_E35_{QWEN,GEMMA,AYA}`** & **`P5_B2_RELEASE_E38_{QWEN,GEMMA,AYA}`** (paired `image_first` baseline rows/logits/features on `e38.screen_visual_fallback`).

### 1.2 Parallel Execution Graph (6 L4 GPU Runs → 6 CPU Scorers → 1 Checkpoint)

```text
P5_TRACK_B_PLAN + P5_B2_RELEASE_{E35,E38}_*
   │
   ├──► D2-A GPU [3 parallel L4s]: d2_localize_gpu (qwen, gemma, aya)
   │       └── Captures pre_answer at L/4, L/2, 3L/4, L in 1 pass (~16,128 forwards/model)
   │             └──► d2_score_localize [3 parallel CPUs] -> P5_D2_LOCALIZE_SCORE_<M>
   │
   └──► D2-B GPU [3 parallel L4s]: d2_order_gpu (qwen, gemma, aya)
           └── Tests Caption+Cue -> Image -> Question on balanced SCREEN (~5,376 forwards/model)
                 └──► d2_score_order [3 parallel CPUs] -> P5_D2_ORDER_SCORE_<M>
                        │
                        ▼
               d2_checkpoint [1 CPU] -> P5_D2_CHECKPOINT (locks Stage D3 hook depths & strategy)
```

---

## 2. Shared Adapter Extensions (`src/phase5/b2_adapter.py`)

Preserve existing unhooked/default B2 behavior verbatim (so any call with default flags remains bit-identical):
1. **Multi-depth `pre_answer` capture (`behavior(..., state_depths=None)`):**
   - Accepts an optional tuple of 1-based decoder block depths (specifically `decoder_depths(len(self.blocks))`: `qwen [9, 18, 27, 36]`, `gemma [9, 17, 26, 34]`, `aya [8, 16, 24, 32]`).
   - Registers prefill-only forward hooks across `state_depths`, retaining `d{depth}_pre_answer` (`h[0, prepared.last]`, `<f4`) in the single prompt prefill pass (`h.shape[:2] == (1, len(prepared.ids))`).
2. **Modality-ordered prompt preparation (`prepare_ordered(row, prefix_text, question_text, *, order, purpose)`):**
   - `order="image_first"`: identical to `B2` (`[{"type": "image"}, {"type": "text", "text": prefix_text + question_text}]`).
   - `order="caption_cue_first"`: `[{"type": "text", "text": prefix_text}, {"type": "image"}, {"type": "text", "text": question_text}]`, keeping every character of `LEGEND`, `Caption:\n{caption}`, `{CUE}`, and `{question}` **byte-for-byte identical** to [prompts.py](../src/phase5/prompts.py).
   - Verifies exact visual-token preservation (`len(positions)` matches canonical `image_first`), causal ordering `prefix_tokens < image_tokens < question_tokens`, trailing boundary `prepared.last`, and post-expansion `Yes`/`No` `continuation_ids`. If a model's processor/template rejects `[text, image, text]` or duplicates `<image>`, returns an explicit `unsupported_by_template` reason cleanly.

---

## 3. Worker Specifications & Disjoint File Ownership

### 3.1 Lane D2-A — `d2_localize_gpu` & `d2_score_localize` (Layer-Wise Override Localization)
- **Owned files:** `src/phase5/d2_localize_gpu.py`, `src/phase5/d2_score_localize.py`, `scripts/phase5/run_p5_d2_localize_gpu.ipynb`, `scripts/phase5/run_p5_d2_score_localize.ipynb`, `tests/test_phase5_d2_localize.py`.
- **GPU Budget & Scope (`<= 16,128` forwards/model, ~30–40 min/L4):**
  - **`fit` component (`<= 8,064` forwards):** Exact `plan["e38"]["fit_panels"]` (`<= 24+24` images/cat × 14 × 4 × 3 arms: `no_cue`, `consistent`, `contradictory`).
  - **`screen_balanced` component (`<= 8,064` forwards):** Exact `plan["e38"]["screen_visual_fallback"]` (`<= 24+24` images/cat × 14 × 4 × 3 arms: `no_cue`, `consistent`, `contradictory`).
  - Captures in **one pass per prompt**: first-step `Yes`/`No` constrained logits (`logits`), greedy 8-token answer (`raw_text`, `parsed`), and `d{depth}_pre_answer` (`<f4`) at all 4 depths `decoder_depths(L)`.
  - **FIT Smoke Gate (`P5_D2_LOCALIZE_SMOKE_<MODEL>`):** Verifies repeat determinism (`repeat_atol`/`repeat_rtol`) across all 4 captured depth vectors, finite logits, exact prompt boundary, and **midpoint parity** of `d{midpoint}_pre_answer` & `logits` against `P5_B2_RELEASE_E38_<MODEL>` `fit` fixtures.
  - **Chunking & Storage:** Deterministic `step = 256` chunks (`phase5/track_d/outputs/d2_localize/<model>/` & `phase5/track_d/features/d2_localize/<model>/`, explicit resume), publishing `P5_D2_LOCALIZE_RELEASE_<MODEL>`.
- **CPU Scorer (`d2_score_localize`, `--model qwen|gemma|aya`, 3 parallel CPU runs):**
  1. Reproduces behavior `no_cue` / `consistent` / `contradictory` constrained AUROC and `positive`/`negative` flip rates on `screen_balanced`, verifying exact match against `P5_B2_RELEASE_E35` / `E38` (`max_abs_diff <= repeat_tol`).
  2. At **each** scheduled depth $d \in \{L/4, L/2, 3L/4, L\}$, fits the exact `b3_e38.probes` recipe on `FIT`:
     - `neutral` truth probe (`FIT no_cue`),
     - `cue_invariant` truth probe (`FIT consistent + contradictory`, balanced weight),
     - `cue_override` signal probe (`FIT contradictory` vs `consistent` / cue-polarity `present` vs `absent`, quantifying when cue text enters `pre_answer`),
     - Plus cross-depth `cued − no_cue` representation shift norm $\|\Delta_{\text{conf}}(d)\|_2$.
  3. Evaluates all 4 depths on `screen_balanced` per language (`en, hi, bn, te`), generating the **depth-by-depth override curve** (`L/4 → L/2 → 3L/4 → L`):
     - `truth_auroc_c(d)` (`cue_invariant` on `contradictory`) vs. `beh_auroc_c`,
     - `truth_flip(d)` vs. `beh_flip`,
     - `cue_polarity_auroc(d)` (decodability of the conflicting text cue itself).
  4. Emits `phase5/track_d/results/d2_localize/<model>/<run_id>/` (`kind="p5_d2_localize_score"`, `schema="phase5.d2.localize_score.v1"`, printed `P5_D2_LOCALIZE_SCORE_<MODEL>`).

### 3.2 Lane D2-B — `d2_order_gpu` & `d2_score_order` (Modality/Cue Ordering Defense)
- **Owned files:** `src/phase5/d2_order_gpu.py`, `src/phase5/d2_score_order.py`, `scripts/phase5/run_p5_d2_order_gpu.ipynb`, `scripts/phase5/run_p5_d2_score_order.ipynb`, `tests/test_phase5_d2_order.py`.
- **GPU Budget & Scope (`<= 5,376` forwards/model, ~15–20 min/L4):**
  - Uses `plan["e38"]["screen_visual_fallback"]` (`<= 24+24` images/cat × 14 × 4 = `<= 2,688` cells/arm) across **2 arms**:
    1. `no_cue` (`Caption → Image → Question`, neutral non-harm & ordering baseline),
    2. `contradictory` (`Caption + Contradictory Cue → Image → Question`, causal attention-ordering defense).
  - Prompt prefix (before `[image]`): `Identify categories present in the supplied image.\n\n{legend}\n\nCaption:\n{caption}\n\n{cue_line}`
  - Prompt suffix (after `[image]`): `{question}` (`Is the category "{category}" present in the image? Reply with exactly Yes or No.`)
  - **FIT Order-Smoke Gate (`P5_D2_ORDER_SMOKE_<MODEL>`):** Runs `fit_smoke_seed_rows` (`en, hi, bn, te`, `no_cue`, `contradictory`, longest sequence) verifying `[text, image, text]` support, exact visual-token count equal to `image_first`, `prefix < image < question` spans, finite single-token `Yes`/`No` `options()`, and repeat determinism. Fails closed to an explicit `order_status="unsupported_by_template"` receipt if the processor/template rejects `[text, image, text]`.
  - **Outputs:** Behavior-only chunks (`step = 256`, zero hidden-state arrays stored) under `phase5/track_d/outputs/d2_order/<model>/`, publishing `P5_D2_ORDER_RELEASE_<MODEL>`.
- **CPU Scorer (`d2_score_order`, `--model qwen|gemma|aya`, 3 parallel CPU runs):**
  - Joins every `caption_cue_first` `SCREEN` cell 1-to-1 with baseline `image_first` (`P5_B2_RELEASE_E35` `neutral` and `P5_B2_RELEASE_E38` `screen_cued`) on `e38.screen_visual_fallback`.
  - Computes `(2000, 360)` paired bootstrap contrasts (`caption_cue_first − image_first`) per language (`en, hi, bn, te` and `Indic − En`) for:
    - Contradictory `constrained_auroc`, `parsed_accuracy`, `format_compliance`, and `positive` / `negative` / `overall` conditional cue flips;
    - Neutral `no_cue` non-harm delta (`AUROC` and `format_compliance`).
  - Emits `phase5/track_d/results/d2_order/<model>/<run_id>/` (`kind="p5_d2_order_score"`, `schema="phase5.d2.order_score.v1"`, printed `P5_D2_ORDER_SCORE_<MODEL>`).

### 3.3 Coordinator D2-C — `d2_checkpoint` (1 CPU run)
- **Owned files:** `src/phase5/d2_checkpoint.py`, `scripts/phase5/run_p5_d2_checkpoint.ipynb`, `tests/test_phase5_d2_checkpoint.py`.
- **Inputs:** `P5_D1_AUDIT`, `P5_D2_LOCALIZE_SCORE_{QWEN,GEMMA,AYA}`. A completed Qwen ordering score is optional and descriptive in the active run.
- **Decision Rules Locked for Stage D3 (`P5_D2_CHECKPOINT`):**
  1. **Target Depth Selection per Model (`target_depth`, `candidate_depths` for `DEV-S`):**
     - From `d2_localize`, locate the **latest** depth $d^*$ where `cue_invariant` `contradictory` AUROC preserves at least `95%` of its `L/2` score (and stays `>= 0.80`).
     - Default Stage D3 primary hook site to $d^*$ (typically `3L/4` if override occurs cleanly between `3L/4 → L`, or `L/2` if truth already decays by `3L/4`), and pass candidate depth set `[d*, ...]` to Stage D3's `DEV-S` sweep.
     - *(Note: if `d* != midpoint`, Stage D3 runs a tiny `FIT` direction extraction at `d*`—already covered by `D2-A`'s saved `FIT` `d{depth}_pre_answer` vectors with zero new `FIT` GPU runs!)*
  2. **Prompt Defense vs. Activation Rescue Policy:**
     - Classifies `D2-B` per model as `"full_rescue"`, `"partial_mitigation"`, `"no_gain"`, or `"unsupported_by_template"` (`contradictory` AUROC gain `>= +0.05` & `CI lower > 0` with `no_cue` drop `<= 0.01`).
     - Locks whether Stage D3 evaluates `activation_rescue` on canonical `image_first` alone or additionally tests `ordering + activation_rescue`.
- **Output:** `phase5/track_d/plans/d2_checkpoint/<run_id>/` (`kind="p5_d2_checkpoint"`, `schema="phase5.d2.checkpoint.v1"` + `d2_review.md`), printed `P5_D2_CHECKPOINT`.

---

## 4. Implementation Order & Test Checklist

1. **`b2_adapter.py` + `tests/test_phase5_d2_adapter.py`:** Add `state_depths` hook support and `prepare_ordered(..., order=...)` while verifying zero change to legacy `B2` calls.
2. **D2-A (`d2_localize_gpu.py`, `d2_score_localize.py`, notebooks, `tests/test_phase5_d2_localize.py`):** Test 4-depth capture shapes, `FIT`-only CV fit (zero `SCREEN` leak), and depth-curve scoring.
3. **D2-B (`d2_order_gpu.py`, `d2_score_order.py`, notebooks, `tests/test_phase5_d2_order.py`):** Test `[text, image, text]` ordering invariants, unsupported-template fail-closed path, and paired bootstrap contrast against `image_first`.
4. **D2-C (`d2_checkpoint.py`, notebook, `tests/test_phase5_d2_checkpoint.py`):** Test depth-selection rules (`L/2` vs `3L/4` collapse regimes) and D3 handoff schema.

## 5. Execution notes

- Start D2-A in FIT smoke-only mode and reuse passing smoke receipts for the same model and lane. Start the CPU scorer after each full localization release. In the CPU checkpoint notebook, set `SKIP_ORDER = True` and leave `ORDER_SCORES = {}` unless a completed Qwen CPU score already exists. The checkpoint still requires all three localization scores and disables joint ordering plus activation for D3.
- The GPU runner resumes completed chunks under the same identity. Keep one writer per model and lane. CPU localization verifies the saved B2 SCREEN answers and the midpoint FIT cross-validation before publishing a depth curve.
- The ordering scorer compares constrained AUROC on the shared available-logit cells. Its paired cue-flip contrast uses neutral-correct cells with valid answers in both orders. It also records each order's native conditional denominators.
- The checkpoint uses the four-language macro accessibility curve. It leaves the hook depth unresolved if the saved intervals lack support. Full ordering rescue requires the gain and neutral non-harm criteria in all four languages. Supported partial mitigation requires neutral non-harm in all four.
- The original duration ranges are planning estimates. Use the first completed chunk for a model-specific projection, especially for Aya.

## 6. Registered D2 receipts (1 December 2026)

Aya ordering ended with `unsupported_by_template`. The verified smoke receipt reports `bn/no_cue: Changed visual-token inventory`. The reordered Bengali neutral fixture failed the visual-token span check, which requires a nonempty contiguous span with the baseline token count. Retain the terminal GPU receipt for reporting.

Gemma also reportedly returned `unsupported_by_template`. Its exact diagnostic reason is pending the smoke receipt. The Aya localization smoke and Qwen ordering smoke are separate receipts.

| Receipt | Path | SHA-256 |
|---|---|---|
| `P5_D2_LOCALIZE_SMOKE_AYA` | `phase5/track_d/plans/d2_localize_smoke/aya/9c8bf7b62eefdfe78beb5da249c88ca94a5fe079ef6e7f352d842a221feab521/20261201T135651Z-599a8399a00243f6bfc5dab269c6b177/_COMPLETE.json` | `fb3915e6bd6caa296735b8ffd88c0753a5741cb4cbfdd8bd2b0379ff2b3f75b8` |
| `P5_D2_ORDER_SMOKE_AYA` | `phase5/track_d/plans/d2_order_smoke/aya/e49ad3ce78d6184fc695f65db2c0f42099f5466e5b776e3c5a78748ec2b265f5/20261201T144244Z-bb0c1d228c50426bae36ba0e80921514/_COMPLETE.json` | `a9412babb873df472aab1070b1743b5ce742f579ef22b795d7fe5a002d7a7ce6` |
| `P5_D2_ORDER_RELEASE_AYA` | `phase5/track_d/plans/d2_order_release/aya/e49ad3ce78d6184fc695f65db2c0f42099f5466e5b776e3c5a78748ec2b265f5/20261201T144245Z-a6ae1e0a5eeb4687af7f0828c8b7e3ed/_COMPLETE.json` | `904ef6da92c26db18c88fa74c0b87b4d3058c3bf507ed11e198cd24109be1fb2` |
| `P5_D2_ORDER_SMOKE_QWEN` | `phase5/track_d/plans/d2_order_smoke/qwen/6940359c38129fdcba07d6b3405e270b25796082e761a4c3292e2fdee1ab9ee1/20261201T150026Z-0f29ed524db8471ebfe0f9182d58cec4/_COMPLETE.json` | `7e7f39e5f48413faebcf40bab2b8f314ec11cc7bb2091669c568def858f71b8a` |
| `P5_D2_LOCALIZE_SMOKE_QWEN` | `phase5/track_d/plans/d2_localize_smoke/qwen/ac30cd7e90133394a7630c372e2e61ab34a8e0227de088819c719cda71e708a0/20261201T152411Z-6218e53f9c71435ea184211dbe59000a/_COMPLETE.json` | `524f9af29c456e52c644e012a9380cc97aef3b724c47f516a26bd14d4a0160b6` |
| `P5_D2_LOCALIZE_RELEASE_QWEN` | `phase5/track_d/plans/d2_localize_release/qwen/ac30cd7e90133394a7630c372e2e61ab34a8e0227de088819c719cda71e708a0/20261201T172713Z-734001c8fb0f47a2bd9ceb7934bd5f01/_COMPLETE.json` | `d90e1869c78550f58553e92cf90ce0775038c7ef88b611a45d61f4bdf3bc070a` |
| `P5_D2_LOCALIZE_SMOKE_GEMMA` | `phase5/track_d/plans/d2_localize_smoke/gemma/09b9eccdcf792794cad9b67c72d2c517581555d6a49453763ac09d8818110d84/20261201T173300Z-b5d2732b92f745599c36226458d0d186/_COMPLETE.json` | `92266f28167f124762ce6dbb4780cc98a06c966fcceb81155bdc6fff58bc8755` |
| `P5_D2_LOCALIZE_RELEASE_GEMMA` | `phase5/track_d/plans/d2_localize_release/gemma/09b9eccdcf792794cad9b67c72d2c517581555d6a49453763ac09d8818110d84/20261201T232143Z-b7afd3d3d55944a3808b936377631a54/_COMPLETE.json` | `c391283bba6ae425061cc7c75a8367ff5cbd25847b56f207ebb8577fdf2a49ef` |
| `P5_D2_LOCALIZE_RELEASE_AYA` | `phase5/track_d/plans/d2_localize_release/aya/9c8bf7b62eefdfe78beb5da249c88ca94a5fe079ef6e7f352d842a221feab521/20261202T021520Z-3aafcf4a7c09480b84764bbc00d824e1/_COMPLETE.json` | `b0ec4690519a66312f107daaa93a296ae123756ffad860050c02cb2d0502bd91` |

The Aya D2-A disconnect log ends with all 8,064 FIT rows and 4,352 of 8,064 SCREEN rows checkpointed. Resume on the same Drive and L4 using the original Aya D2-A settings with `SMOKE_ONLY = False` and `RESUME_RELEASE = None`. The worker discovers and verifies saved chunks by run identity. Aya resumed and published the registered final release on 2 December 2026.

## 7. D2-A CPU localization scores (2 December 2026)

| Receipt | Path | SHA-256 |
|---|---|---|
| `P5_D2_LOCALIZE_SCORE_QWEN` | `phase5/track_d/results/d2_localize/qwen/20261202T025652Z-569d598c1eac4f5086c13bcf5648d16f/_COMPLETE.json` | `05fa24df0190ca7193f6f5dc9fc1744834c80824c98d6fbc52e6efaa6013916f` |
| `P5_D2_LOCALIZE_SCORE_GEMMA` | `phase5/track_d/results/d2_localize/gemma/20261202T030017Z-720b8b36199446e8be99fe417b3a2380/_COMPLETE.json` | `3222e39c279169b38b6c7550d9edf71f5a25952226db26052dcac4395fc52db2` |
| `P5_D2_LOCALIZE_SCORE_AYA` | `phase5/track_d/results/d2_localize/aya/20261202T030318Z-a87c3a369c054118832ee6745a003243/_COMPLETE.json` | `049ca1e09505048f19dffcf1e5731483ee738144894951cd61609505df147189` |

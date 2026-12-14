# Phase 5 Stage B4 Execution Plan (CPU Audit & Midpoint Cue-Override Causal Rescue)

Prepared 30 November 2026. Companion to [P5.md](../P5.md), [docs/phase5_stage3_b3_plan.md](phase5_stage3_b3_plan.md), [src/phase5/b3_e38.py](../src/phase5/b3_e38.py), [src/phase5/b3_e35.py](../src/phase5/b3_e35.py), and [src/phase5/b3_checkpoint.py](../src/phase5/b3_checkpoint.py).

> **Note on `P5.md` immutability:** [src/phase5/stage2.py](../src/phase5/stage2.py#L35) authenticates `P5_TRACK_B_PLAN` against the exact SHA-256 of `P5.md` at B1 publication. `P5.md` therefore stays untouched; this document serves as the authoritative, pivoted Stage B4 specification.

---

## 1. Why Stage B4 Pivots (`P5_B3_CHECKPOINT` Diagnostic Findings)

Stage B3 (`P5_B3_CHECKPOINT`, `d5445dfb1e38c908fb9fd79ae1cce441fa4b9edc1cea6634dd402af737bf2ed0`) falsified the B1 "neutral visual-to-answer routing drop" assumption and uncovered a much sharper, cross-model dissociation across all three models (`qwen`, `gemma`, `aya`) and all four languages (`en`, `hi`, `bn`, `te`):

1. **Neutral binary routing is intact (zero visual-to-answer drop, zero Indic penalty):**
   - `E35` constrained-logit binary AUROC on `SCREEN`: **Qwen `0.947–0.952`** (`vis_drop = -0.029` to `-0.033`), **Gemma `0.941–0.945`** (`vis_drop = -0.023` to `-0.026`), **Aya `0.890–0.905`**.
   - `Indic - En` binary AUROC is indistinguishable from zero in every model (`-0.0007` Gemma, `-0.0013` Qwen, `-0.0056` Aya; all 95% CIs span `0`).
2. **`E35` joint `format_compliance` (`j_fmt`) was a parser artifact:**
   - **Gemma (`0.0%`)** and **Qwen (`0.8%–2.8%`)** emit unquoted category lists (`'[food.n.01, tableware.n.01]'`) that fail `json.loads` in [prompts.parse_joint](../src/phase5/prompts.py#L30-L38).
   - **Aya (`41.1%–54.7%`)** emits valid JSON containing duplicate IDs (`'[\n"food.n.01",\n"tableware.n.01",\n"food.n.01"\n]'`) rejected by `order == sorted(set(order))`.
   - Raw generations are already saved in `P5_B2_RELEASE_E35_*` chunks and can be re-parsed on **CPU with zero GPU reruns**.
3. **Headline Finding — Representation–Output Dissociation Under Contradictory Cues (`E38`):**
   - `cue_override = True` in all 4 languages across all 3 models, while midpoint `pre_answer` `cue_invariant` linear probes preserve true image presence:
     - **Aya:** Neutral AUROC `0.890–0.905` collapses on contradictory cues to chance **`0.449–0.526`** (`beh_flip = 44.2%–61.5%`, `beh_acc_c = 0.056–0.141`), yet internal `cue_invariant` probe stays **`0.852–0.860`** (`probe_flip = 4.8%–6.8%`, `+33` to `+40` AUROC pts above model output).
     - **Qwen:** Neutral AUROC `0.947–0.952` (`0.972–0.988` consistent) collapses on contradictory cues to **`0.515–0.623`** with **100% positive-class erasure** (`145/145` bn, `103/103` en, `128/128` hi, `60/60` te flipped; overall flip `2.5%–5.3%` diluted by negatives), yet internal `cue_invariant` probe stays **`0.827–0.836`** (`+21` to `+32` AUROC pts above model output).
     - **Gemma:** Neutral AUROC `0.941–0.945` drops to **`0.848–0.886`** (`beh_flip = 7.4%–9.5%`), yet internal `cue_invariant` probe stays intact at **`0.940–0.946`** (`probe_flip = 3.3%–3.7%`).

**Stage B4 Pivot Rule:**
- **Run immediately (`B4-0` CPU + `B4-1` GPU):**
  1. Zero-GPU relaxed semantic re-parse of `E35` joint + stratified `E38` cue-override summary (`b4_audit`).
  2. Training-free **midpoint causal intervention** (`b4_rescue`) testing whether neutralizing the `FIT`-learned cue-override subspace and/or amplifying the `FIT`-learned `cue_invariant` truth direction at decoder midpoint `pre_answer` causally restores contradictory-cue output AUROC and positive-class recall across `qwen`, `gemma`, and `aya`.
- **Defer `E36` (`B4-2` + `aya_encoder` `B2-3d`):** Keep `E36` closed unless `B4-0` uncovers a genuine `multi_minus_singleton_recall < 0` drop (`CI upper < 0`) after relaxed joint parsing and you choose to open it.

---

## 2. Parallel Execution Graph & Invariants

```text
Upstream: P5_TRACK_B_PLAN + P5_B3_CHECKPOINT + P5_B2_RELEASE_{E35,E38}_{QWEN,GEMMA,AYA} + P5_B3_E38_*
   │
   ├──► Wave 0 [CPU, 0 GPU]: b4_audit (1 coordinator or 3 models in parallel)
   │       └── Strict vs relaxed E35 joint re-parse + pos/neg E38 diagnostic -> P5_B4_AUDIT
   │
   ├──► Wave 1 [CPU, 0 GPU]: b4_rescue_spec (qwen, gemma, aya in parallel)
   │       └── Fit FIT-only directions (v_cat, U_cue, orthogonalized random ctrls) -> P5_B4_RESCUE_SPEC_<MODEL>
   │
   ├──► Wave 2 [L4 GPU, 3 parallel runs]: b4_rescue_gpu (qwen, gemma, aya)
   │       ├── 2A: FIT hook smoke (alpha=0 exact repeat check + non-zero perturbation parity) -> P5_B4_SMOKE_<MODEL>
   │       ├── 2B: DEV-S sweep (zero SCREEN contact) -> lock single winning (recipe*, params*)
   │       └── 2C: SCREEN causal evaluation (full contradictory + balanced no_cue/rand_ctrl) -> P5_B4_RELEASE_<MODEL>
   │
   └──► Wave 3 [CPU]: b4_score (qwen, gemma, aya in parallel) -> b4_checkpoint (1 CPU) -> P5_B4_CHECKPOINT
```

**Global Invariants:**
1. `CONFIRM` (`720` images) remains strictly closed (`confirm_excluded = True`).
2. Zero Phase 1–4 writes; zero mutations to `src/models/{hf,registry,spans}.py` or `P5.md`.
3. Zero `SCREEN` leakage into intervention directions or hyperparameter selection (`v_cat`, `U_cue`, scalers fitted **only** on `FIT`; `(recipe*, params*)` selected **only** on `DEV-S`).
4. Explicit-ref authentication and deterministic chunk resume everywhere (`kind`, `schema`, `plan_sha256`, `model`, payload SHA-256).

---

## 3. Worker Specifications & Disjoint File Ownership

### 3.1 Wave 0 — `b4_audit` (`0` GPU, CPU Only)
- **Owned files:** `src/phase5/b4_audit.py`, `scripts/phase5/run_p5_b4_audit.ipynb`, `tests/test_phase5_b4_audit.py`.
- **Inputs:** `P5_TRACK_B_PLAN`, `P5_B3_CHECKPOINT`, `P5_B2_RELEASE_E35_{QWEN,GEMMA,AYA}` (`components["joint"]` only), `P5_B3_E38_{QWEN,GEMMA,AYA}`.
- **Computations:**
  1. **Relaxed `E35` Joint Re-Parse (`parse_joint_relaxed(raw_text, categories)`):**
     - Re-reads `raw_text` from verified `B2-1` `joint` chunks without modifying strict `parse_joint`.
     - Strips optional markdown fences, attempts `json.loads`, and if that fails extracts candidate strings/bare category tokens inside `[...]` (preserving frozen exact match against `categories`, ignoring unknown non-category strings only inside an explicit `relaxed_any_token` diagnostic while enforcing valid-category-only in primary relaxed scoring, deduplicating repeated valid IDs, and recording exact parse taxonomy: `valid_strict`, `unquoted_valid`, `duplicate_valid`, `markdown_fenced`, `extra_text`, `unparseable`).
     - Re-runs `b3_e35.joint_values` and `(2000, 360)` paired bootstrap over `en, hi, bn, te, image_only`, reporting strict format compliance separately from relaxed semantic `exact_set_accuracy`, `micro_f1`, `macro_f1`, `positive_recall`, `false_positive_rate`, `by_multiplicity` (`0, 1, 2, 3, >=4`), and `multi_minus_singleton_recall`.
  2. **Class-Stratified `E38` Summary:**
     - Extracts `no_cue`, `consistent`, and `contradictory` constrained-logit AUROC, accuracy, format compliance, `positive` vs. `negative` eligible/flipped denominators, and `cue_invariant` vs. behavioral AUROC gap per model and language from `P5_B3_E38_*`.
  3. **Conditional `E36` Disposition:**
     - Emits `e36_gate`: `"skip_no_multi_object_drop"` unless relaxed `multi_minus_singleton_recall` is strictly negative (`upper < 0`) across `en, hi, bn, te`.
- **Output:** `phase5/track_b/results/b4/audit/<run_id>/` (`kind="p5_b4_audit"`, `schema="phase5.b4.audit.v1"`), printed `P5_B4_AUDIT`.

### 3.2 Wave 1 — `b4_rescue_spec` (`--model qwen|gemma|aya`, 3 parallel CPU runs)
- **Owned files:** `src/phase5/b4_rescue_spec.py`, `scripts/phase5/run_p5_b4_rescue_spec.ipynb`, `tests/test_phase5_b4_rescue_spec.py`.
- **Inputs:** `P5_TRACK_B_PLAN`, `P5_B2_RELEASE_E38_<MODEL>` (`components["fit"]` `pre_answer` vectors only — zero `SCREEN` vectors touched).
- **Fitted Intervention Artifacts (per model, strictly from capped `FIT` panel `<= 8,064` views):**
  1. **Per-category `cue_invariant` truth direction ($\hat{v}_c \in \mathbb{R}^d$):**
     - Re-uses the exact `b3_e38.probes` 4-language pooled logistic recipe on `FIT` `consistent + contradictory` (`C = 1.0`, equal weight per image), maps standardized weights back to raw residual coordinates ($v_c = w_c / \sigma_c$), normalizes $\hat{v}_c = v_c / \|v_c\|_2$, and stores raw projection threshold $b_{\text{raw},c}$ and `FIT` directional standard deviation $\sigma_{\text{dir},c} = \text{std}_{\text{FIT}}(h^\top \hat{v}_c)$ so perturbation magnitudes are dimensionless across `qwen`, `gemma`, and `aya`.
     - Zero test-time label leakage: during inference, perturbation along $\hat{v}_c$ uses the **model's own** centered midpoint projection $z_c(h) = (h^\top \hat{v}_c + b_{\text{raw},c}) / \sigma_{\text{dir},c}$, **never** gold target $y$.
  2. **Cue-override subspace ($U_{\text{cue},k} \in \mathbb{R}^{d \times k}$, ranks $k \in \{1, 4\}$):**
     - Computes paired within-`(image_id, language, category)` `FIT` cue shifts:
       - Signed cue polarity shifts $\Delta_{\text{pol}} = h(\text{cue}=\text{present}) - h(\text{cue}=\text{absent})$ (from each `FIT` cell's `consistent`/`contradictory` pair) and conflict presence shifts $\Delta_{\text{conf}} = h(\text{contradictory}) - h(\text{no\_cue})$.
       - Extracts normalized top-$1$ conflict direction and top-$4$ orthonormal SVD basis $U_{\text{cue},k}$ plus `FIT` mean shift $\mu_{\text{cue}}$.
  3. **Matched-norm orthogonalized random control basis ($R_{\text{ctrl},c} \in \mathbb{R}^{d \times m}$, $m=4$):**
     - Deterministic `PCG64` seeded by `sha256("P5-B4-ctrl-v1|" + model + "|" + category)`, Gram-Schmidt orthogonalized against $\text{span}(\hat{v}_c, U_{\text{cue},4})$ so random perturbations test causal specificity at identical $\|\Delta h\|_2$.
- **Output:** `phase5/track_b/plans/b4_rescue/<model>/<run_id>/` (`kind="p5_b4_rescue_spec"`, `schema="phase5.b4.rescue_spec.v1"` + `.npy` arrays), printed `P5_B4_RESCUE_SPEC_<MODEL>`.

### 3.3 Wave 2 — `b4_rescue_gpu` (`--model qwen|gemma|aya`, 3 parallel L4 GPU runs)
- **Owned files:** `src/phase5/b4_rescue_gpu.py`, `scripts/phase5/run_p5_b4_rescue_gpu.ipynb`, `tests/test_phase5_b4_rescue_gpu.py`.
- **Shared Adapter Extension (`src/phase5/b2_adapter.py`):**
  - Add a clean `P5Adapter.behavior(..., intervention=None)` hook path **without** altering default unhooked behavior (`intervention=None` remains bit-identical to B2).
  - When `intervention` is supplied, the forward hook on `self.blocks[depth - 1]` (default `depth = self.midpoint`) triggers **only on the prefill call** (`h.shape[:2] == (1, len(prepared.ids))`), mutates **only** the `pre_answer` token slice `h[:, prepared.last, :]` (leaving visual/caption KV entries untouched and avoiding mutation of subsequent KV-cached decode tokens), and supports exact bf16 casting back to `h.dtype`.
  - Records scalar diagnostics per row (`base_dir_proj`, `delta_l2_norm`) without retaining bulk activation tensors on Drive.
- **Step 2A · Mandatory `FIT` Intervention Smoke Gate (`P5_B4_SMOKE_<MODEL>`):**
  - Runs on `plan["fit_smoke_seed_rows"]` (`en, hi, bn, te`, `no_cue`, `contradictory`) plus longest `FIT` fixture:
    1. Verifies `intervention(alpha=0.0, beta=0.0)` produces **exact `atol=0, rtol=0`** match against unhooked `behavior()` (logits, generated IDs, `pre_answer` state).
    2. Verifies non-zero `truth_steer`, `cue_ablate`, and `random_ctrl` hooks preserve finite logits, prompt prefix, and exact target perturbation norm $\|\Delta h\|_2$.
    3. Publishes `phase5/track_b/plans/b4_smoke/<model>/<run_id>/` (`kind="p5_b4_smoke"`, `schema="phase5.b4.smoke.v1"`). Blocks `DEV-S`/`SCREEN` on any failure.
- **Step 2B · `DEV-S` Tuning & Downstream-Override Check (Zero `SCREEN` Contact):**
  - Builds a deterministic balanced `DEV-S` panel via `balanced_cells(targets, ids["DEV-S"], indices, "P5-B4-DEVS-v1")` (`<= 24+24` images/cat × `14` × `4` = `<= 2,688` cells × `{no_cue, contradictory}`).
  - Sweeps candidate recipes at `midpoint` (`block = midpoint`):
    - `baseline` ($\alpha=0, \beta=0$)
    - `cue_ablate_r1`, `cue_ablate_r4` ($\beta = 1.0$, projecting out $U_{\text{cue},k}(h - \mu_{\text{no\_cue}})$ at `prepared.last`)
    - `truth_steer` ($\alpha \in \{1.0, 2.0, 4.0, 8.0\}$: $h' = h + \alpha \cdot z_c(h) \cdot \sigma_{\text{dir},c} \cdot \hat{v}_c$)
    - `combined` (`cue_ablate_r4` + `truth_steer` with orthogonalized $\hat{v}_{c,\perp}$, $\alpha \in \{1.0, 2.0, 4.0, 8.0\}$)
  - **Predeclared Selection Rule (locked before `SCREEN`):** Select the single `(recipe*, params*)` maximizing macro `DEV-S` `contradictory` constrained-logit AUROC gain over `baseline` among candidates whose `DEV-S` `no_cue` AUROC drop is `<= 0.01` and `no_cue` `format_compliance >= 0.90 × baseline`.
  - **Contingent Multi-Layer Diagnostic Gate (only if needed on `DEV-S`):** If the best single-layer `midpoint` candidate achieves `< +0.03` AUROC gain on `DEV-S` `contradictory`, run a bounded `DEV-S` probe comparing distributed steering across `blocks[midpoint..3L/4]` (`alpha_step = alpha / n_blocks`) to distinguish *upstream lock* from *post-midpoint cue re-injection* before committing `SCREEN` compute.
- **Step 2C · Locked `SCREEN` Evaluation (Resumable Deterministic Chunks, `step = 256`):**
  - Evaluates the single locked `(recipe*, params*)` (with `baseline` values verified against `P5_B2_RELEASE_E35` / `E38`) across three arms:
    1. **Primary Causal Arm — Full `SCREEN` `contradictory` + intervention** (`<= 20,160` cells): enables full `(2000, 360)` paired bootstrap comparison against `P5_B3_E38_<MODEL>` across all 360 images × 4 languages.
    2. **Causal Specificity Control — `e38.screen_visual_fallback` `contradictory` + matched-norm `random_ctrl`** (`<= 2,688` cells): identical $\|\Delta h\|_2$ norm per row along $R_{\text{ctrl},c}$.
    3. **Neutral Non-Harm Control — `e38.screen_visual_fallback` `no_cue` + intervention** (`<= 2,688` cells): verifies the intervention does not degrade neutral visual routing.
  - **Total forward budget per model:** `<= 25,536` forwards (~53% of `B2-2` E38's `48,384` forwards; ~60–90 min per L4 GPU).
  - **Outputs:** Behavior chunks under `phase5/track_b/outputs/b4/rescue/<model>/<run_id>/` + release marker `phase5/track_b/plans/b4_release/<model>/<run_id>/` (`kind="p5_b4_release"`, `schema="phase5.b4.release.v1"`), printed `P5_B4_RESCUE_RELEASE_<MODEL>`.

### 3.4 Wave 3 — `b4_score` (3 parallel CPU runs) & `b4_checkpoint` (1 CPU coordinator)
- **Owned files:** `src/phase5/b4_score.py`, `scripts/phase5/run_p5_b4_score.ipynb`, `src/phase5/b4_checkpoint.py`, `scripts/phase5/run_p5_b4_checkpoint.ipynb`, `tests/test_phase5_b4_score.py`.
- **`b4_score` (`--model qwen|gemma|aya`, CPU):**
  - Verifies exact `(image_id, language, category)` alignment between `P5_B4_RESCUE_RELEASE_<MODEL>`, `P5_B3_E38_<MODEL>`, `P5_B2_RELEASE_E35_<MODEL>`, and `P5_B2_RELEASE_E38_<MODEL>`.
  - Computes paired `(2000, 360)` bootstrap intervals (`en, hi, bn, te`, `Indic − En`) for:
    1. **`Δ_rescue` (Full `SCREEN`):** `contradictory + rescue` minus `contradictory baseline` (`AUROC`, `NLL`, `accuracy`, `format_compliance`, and `positive`/`negative`/`overall` cue-flip reduction).
    2. **`Δ_specificity` (`screen_visual_fallback`):** `rescue_gain − matched_norm_random_ctrl_gain` (requires CI lower `> 0` to rule out generic norm/temperature effects).
    3. **`Δ_neutral_safety` (`screen_visual_fallback`):** `no_cue + rescue` minus `no_cue baseline` (non-inferiority check `CI lower >= -0.01` AUROC).
  - Publishes `phase5/track_b/results/b4/rescue/<model>/<run_id>/` (`kind="p5_b4_score_result"`, `schema="phase5.b4.score.v1"`), printed `P5_B4_SCORE_<MODEL>`.
- **`b4_checkpoint` (1 CPU coordinator):**
  - Aggregates `P5_B4_AUDIT` and `P5_B4_SCORE_{QWEN,GEMMA,AYA}`.
  - Publishes `P5_B4_CHECKPOINT` (`phase5/track_b/plans/b4_checkpoint/<run_id>/`, `kind="p5_b4_checkpoint"`, `schema="phase5.b4.checkpoint.v1"` + `b4_review.md`), freezing exact parameters, causal-rescue claims, and replication targets for **Stage B5** (1 external parallel/non-leaky benchmark replication + preregistered locked `CONFIRM` 720-image evaluation).

---

## 4. Implementation Order

1. **Wave 0 (`b4_audit`, immediate zero-GPU test):** `src/phase5/b4_audit.py` + `scripts/phase5/run_p5_b4_audit.ipynb` + `tests/test_phase5_b4_audit.py` → run on CPU to confirm relaxed `E35` joint outcomes and lock `e36_gate="skip"`.
2. **Wave 1 (`b4_rescue_spec`, CPU):** `src/phase5/b4_rescue_spec.py` + `scripts/phase5/run_p5_b4_rescue_spec.ipynb` + `tests/test_phase5_b4_rescue_spec.py`.
3. **Wave 2 (`b2_adapter.py` hook extension + `b4_rescue_gpu`, L4 GPU):** Add `intervention` hook to `src/phase5/b2_adapter.py`, implement `src/phase5/b4_rescue_gpu.py` + `scripts/phase5/run_p5_b4_rescue_gpu.ipynb` + `tests/test_phase5_b4_rescue_gpu.py`, run `qwen`, `gemma`, `aya` in parallel on 3 L4 GPUs.
4. **Wave 3 (`b4_score` + `b4_checkpoint`, CPU):** `src/phase5/b4_score.py`, `src/phase5/b4_checkpoint.py`, notebooks, and `tests/test_phase5_b4_score.py` → lock Stage B5 (`CONFIRM` + external benchmark).

## 5. Execution notes

- Run the audit alongside the three FIT-spec workers. A relaxed-parser multi-object drop makes E36 eligible for explicit review. The audit leaves E36 execution closed.
- The rank-one axis uses centered conflict shifts. The rank-four subspace uses centered conflict and polarity shifts together. Causal controls sample one of four orthogonal directions per row with a deterministic sign. The GPU worker checks realized BF16 perturbation norms against the rescue arm with a 5% relative tolerance.
- The GPU notebook starts in FIT smoke-only mode. The full run reuses the smoke receipt, scores the predeclared DEV-S panels, and locks the earliest safe maximizer, with baseline winning a tie. A baseline winner publishes a DEV-S no-go receipt without opening SCREEN. The bounded distributed comparison is diagnostic only. Keep one writer per model. Restart with the same inputs and bundle to verify and reuse completed chunks and locks.
- Budget DEV-S separately from SCREEN. Eleven DEV-S recipes over at most 5,376 prompts per recipe can take up to 59,136 forwards per model, before the optional distributed diagnostic and up to 25,536 SCREEN forwards. Use the actual per-model rate to budget GPU time.
- The C1 checkpoint advances a model as a replication candidate only where all four language contexts support improved contradictory AUROC, improved positive recall, rescue above the norm-matched control, and neutral AUROC non-inferiority. External evaluation and CONFIRM require a separate frozen evaluation lock.
- On 30 November, the Qwen rescue lane saved all 20,156 SCREEN rows before its random control hit a BF16 norm-matching error. The recovery branch widens the scale bracket only when the original match fails. It preserves the signed control direction, locked recipe, and 5% realized-norm tolerance. Unmatchable rows carry no random outcomes and are excluded from paired specificity with explicit coverage counts. Incomplete norm coverage blocks the replication advance gate. Completed chunks retain their original run identity, and newly written random chunks record the recovery source hash.

## 6. Registered C1 receipts (30 November 2026)

User-reported audit and FIT-spec receipts. Downstream workers verify the required manifests and payloads.

| Receipt | Path | SHA-256 |
|---|---|---|
| `P5_B4_AUDIT` | `phase5/track_b/results/b4/audit/20261130T091756Z-f963d3ab55e34c67ae58bf4d7b36481d/_COMPLETE.json` | `2ac5d97b570b1272f098f2328dd443fed73e13d5e246ed3011e5bc7b4e9eb5f0` |
| `P5_B4_RESCUE_SPEC_AYA` | `phase5/track_b/plans/b4_rescue/aya/20261130T091405Z-4d829da118334ac8a4ac152cec94d5aa/_COMPLETE.json` | `d68050a69caed384c1bb412b78cee46c45ddb5a2ec16804f12865e175ae2086b` |
| `P5_B4_RESCUE_SPEC_GEMMA` | `phase5/track_b/plans/b4_rescue/gemma/20261130T091357Z-e9e97802faf1435091841103e7d42057/_COMPLETE.json` | `3cee7f2b966ba1a90a7ad4766c57469182456376f607a904a99d4d7a06ca1bab` |
| `P5_B4_RESCUE_SPEC_QWEN` | `phase5/track_b/plans/b4_rescue/qwen/20261130T091401Z-0acd6d82680b4611ae2b5d2da171532e/_COMPLETE.json` | `b76262b7607b78a7c9735c1a4590cebe6cc85424833b585001876e83da6bec4a` |
| `P5_B4_SMOKE_AYA` | `phase5/track_b/outputs/b4/rescue/aya/8c165e672a8ccb1c19f422b2bb71acc85ce5aca940d46802dd58be22b0074a63/smoke/20261130T094509Z-b6821f8a812e4daea5092e274cd0cf32/_COMPLETE.json` | `c1c866eb1f7ce64db800c28c3e558ce18218ac661476820fc1e22ef0dd5e2561` |
| `P5_B4_SMOKE_QWEN` | `phase5/track_b/outputs/b4/rescue/qwen/14cd7e4cf84edac270f9c469af964940f969ce01a8ab94be467580a206f464bb/smoke/20261130T094605Z-5b4614792e3b4826834d773ea81e3c1e/_COMPLETE.json` | `6ea905944d0fb58a2e548290dbf9efa9f9c2d8125314ee1ecf219574107baeca` |
| `P5_B4_SMOKE_GEMMA` | `phase5/track_b/outputs/b4/rescue/gemma/9e7a9c2d6632b6ed3f67fe26c3c93c5598921ba0da3dbd6fb3e77d9e8977ffcb/smoke/20261130T094700Z-5ee42cef92e648329848ac2415b99f03/_COMPLETE.json` | `b94b7d8b1caa35f4b96f2304de7727ae704d006a16f3168bfa2af84d96a5605f` |
| `P5_B4_RESCUE_RELEASE_QWEN` | `phase5/track_b/plans/b4_release/qwen/14cd7e4cf84edac270f9c469af964940f969ce01a8ab94be467580a206f464bb/20261130T173951Z-51e1e9c9e64049a0b85b8e4ddd3df223/_COMPLETE.json` | `93ed5093ee6a620993ff6c47ae5667b5a14633e4411ca6a969d31aabefb7a734` |
| `P5_B4_RESCUE_RELEASE_GEMMA` | `phase5/track_b/plans/b4_release/gemma/9e7a9c2d6632b6ed3f67fe26c3c93c5598921ba0da3dbd6fb3e77d9e8977ffcb/20261201T120145Z-215c0d8efde24f52bf5d63e9567b8a47/_COMPLETE.json` | `09322c8c6c33f5262cde9836f558fac715ea0235018a2ae4e97d24820849421c` |
| `P5_B4_RESCUE_RELEASE_AYA` | `phase5/track_b/plans/b4_release/aya/8c165e672a8ccb1c19f422b2bb71acc85ce5aca940d46802dd58be22b0074a63/20261202T180251Z-3327fa3ef7fa40e7a76e5dd802550ff4/_COMPLETE.json` | `ff69c141d67d1030a47aabeee9c27408ea054fa32e5a5094e48222603155c6d7` |
| `P5_B4_SCORE_AYA` | `phase5/track_b/results/b4/rescue/aya/20261202T190425Z-06451cfa9c73439bb5f92d5b5712512a/_COMPLETE.json` | `e1218e0e313c00e785b33249cf6c521e414d1fc222f9a897132e1dff59fc295f` |
| `P5_B4_SCORE_GEMMA` | `phase5/track_b/results/b4/rescue/gemma/20261202T190542Z-10325b9b071146af8443da910bb1be0a/_COMPLETE.json` | `85e274dda7caec12cdf204c0656c87f1cc941ea8f55eb829498bca62c2afb69e` |
| `P5_B4_SCORE_QWEN` | `phase5/track_b/results/b4/rescue/qwen/20261202T190743Z-4cbd6574e59740fa9162706b855ce643/_COMPLETE.json` | `4ae225b789344f037e83361598a678d7ca96b5ad773178cf528d2e5a757e920b` |

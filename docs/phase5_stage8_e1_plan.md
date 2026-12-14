# Phase 5 Stage E1 Execution Plan (Readout Geometry & Conflict-Gated Logit-Offset Recovery)

Prepared 5 December 2026. Companion to [P5.md §Track E](../P5.md#track-e--readout-geometry-conflict-gated-offset-recovery--abstention-cpu--zero-forward-extensions), [docs/phase5_stage6_d3_plan.md](phase5_stage6_d3_plan.md), [src/phase5/d2_score_localize.py](../src/phase5/d2_score_localize.py), and [src/phase5/d3_score.py](../src/phase5/d3_score.py).

Stage E1 runs **with zero new `SCREEN` GPU forwards (~5–8 min total)**, keeping `CONFIRM` strictly closed (`confirm_excluded = True`), Phase 1–4 namespaces read-only, and zero `SCREEN` data in any gate, threshold, or offset fit.

---

## 1. Upstream Bindings & Parallel Execution Graph

### 1.1 Explicit Upstream Inputs
- **`P5_TRACK_B_PLAN`** (`p5_track_b_plan`, `phase5.track_b.plan.v1`)
- **`P5_D1_AUDIT`** (`p5_d1_audit`, `phase5.d1.audit.v1`) + **`P5_B3_E38_{QWEN,GEMMA,AYA}`** (for 3-regime `positive`/`negative` flip counts)
- **`P5_D2_LOCALIZE_RELEASE_{QWEN,GEMMA,AYA}`** (`fit` and `screen_balanced` `d{L}_pre_answer` vectors)
- **`P5_D3_CHECKPOINT`** (`409dc2e0...`), **`P5_D3_RESCUE_SPEC_{QWEN,GEMMA,AYA}`**, and **`P5_D3_RESCUE_RELEASE_{QWEN,GEMMA,AYA}`** (`dev_s` chunks + `screen` `rescue`/`random`/`neutral` logits)
- **`P5_B2_RELEASE_E35_{QWEN,GEMMA,AYA}`** & **`P5_B2_RELEASE_E38_{QWEN,GEMMA,AYA}`** (canonical baseline logits & `Yes`/`No` token IDs `options["ids"]`)

### 1.2 Parallel Execution Graph (Up to 6 Independent Runs, 0 `SCREEN` GPU Forwards)

```text
P5_D2_LOCALIZE_RELEASE_* + P5_D3_RESCUE_SPEC_* + P5_D3_RESCUE_RELEASE_* + P5_D1_AUDIT
   │
   ├──► E1-A [3 parallel weights-only runs, ~1–2 min]: e1_readout_geometry (qwen, gemma, aya)
   │       └── W_lm[Yes]−W_lm[No] cosine vs FIT (cue_pol, u_cue, v_cat) + 3-regime pos/neg audit -> P5_E1_GEOM_<M>
   │
   └──► E1-B [3 parallel CPU runs, ~2–3 min]: e1_offset_recovery (qwen, aya primary + gemma diagnostic)
           └── FIT 5-fold OOF conflict gate + DEV-S scalar offsets -> paired SCREEN bootstrap -> P5_E1_OFFSET_<M>
```

---

## 2. Worker Specifications & Disjoint File Ownership

### 2.1 Worker E1-A — `e1_readout_geometry` (`--model qwen|gemma|aya`)
- **Owned files:** `src/phase5/e1_readout_geometry.py`, `scripts/phase5/run_p5_e1_readout_geometry.ipynb`, `tests/test_phase5_e1_readout_geometry.py`.
- **Goal:** Quantitatively test the geometric mechanism behind the 3 `E38` collapse regimes (**Qwen** 100% positive erasure, **Aya** symmetric chance collapse, **Gemma** resistance) without running any model inference.
- **Computations:**
  1. **Exact 3-Regime Behavioral Audit (`P5_D1_AUDIT` / `P5_B3_E38_<M>`):**
     - Records per language (`en, hi, bn, te`) exact `eligible`, `flipped`, and conditional flip rate for `overall`, `positive` (`y=1`, cue=`absent`), and `negative` (`y=0`, cue=`present`), plus `positive − negative` asymmetry interval and `no_cue` vs. `contradictory` constrained AUROC.
  2. **Unembedding Readout Vector Extraction (Weights-Only, 0 Forwards):**
     - Reads canonical `Yes`/`No` continuation token IDs (`options["ids"]`) from verified `B2` outputs.
     - Loads **only** the final decoder norm weight $\gamma_{\text{norm}} \in \mathbb{R}^d$ (RMSNorm/LayerNorm scale before `lm_head`, using safetensors header slicing or lightweight CPU load without GPU inference) and the two output-embedding rows $w_{\text{Yes}}, w_{\text{No}} \in \mathbb{R}^d$ from the pinned checkpoint revision.
     - Forms both the raw readout axis $w_{\text{read}} = \text{normalize}(w_{\text{Yes}} - w_{\text{No}})$ and norm-weighted effective readout axis $w_{\text{eff}} = \text{normalize}(\gamma_{\text{norm}} \odot (w_{\text{Yes}} - w_{\text{No}}))$.
  3. **Alignment Against `FIT` Final-Layer `L` Subspaces (`P5_D3_RESCUE_SPEC_<M>` + `D2-A` `fit` `d{L}_pre_answer`):**
     - Computes exact `FIT` `cue_pol` direction ($\hat{u}_{\text{pol}} = \text{normalize}(\mathbb{E}_{\text{FIT}}[h_L(\text{cue}=\text{present}) - h_L(\text{cue}=\text{absent})])$), `u_cue` (rank 1 and rank 4 SVD basis of conflict shifts), and all 14 `v_cat` visual-truth axes at depth `L`.
     - Reports signed and absolute cosines:
       - $|\cos(w_{\text{eff}}, \hat{u}_{\text{pol}})|$ (cue-polarity readout alignment),
       - $\|U_{\text{cue},4}^\top w_{\text{eff}}\|_2$ (total conflict-subspace projection norm),
       - $\text{mean}_{c} |\cos(w_{\text{eff}}, \hat{v}_c)|$ (visual-truth readout alignment) and the **cue-to-truth alignment ratio** $|\cos(w_{\text{eff}}, \hat{u}_{\text{pol}})| / \text{mean}_c |\cos(w_{\text{eff}}, \hat{v}_c)|$,
       - Plus empirical `FIT` `yes_minus_no` logit shift decomposition (`mean(z_contradictory − z_no_cue)` split by `y=1` [`cue=absent`] vs. `y=0` [`cue=present`]).
- **Output:** `phase5/track_e/results/e1_geometry/<model>/<run_id>/` (`kind="p5_e1_geometry"`, `schema="phase5.e1.geometry.v1"`), printed `P5_E1_GEOM_<MODEL>`.

### 2.2 Worker E1-B — `e1_offset_recovery` (`--model qwen|gemma|aya`, 100% CPU, 0 GPU)
- **Owned files:** `src/phase5/e1_offset_recovery.py`, `scripts/phase5/run_p5_e1_offset_recovery.ipynb`, `tests/test_phase5_e1_offset_recovery.py`.
- **Goal:** Test whether pairing `D3`'s final-layer `truth_steer(L, alpha=8.0)` logits (`+7.0` to `+14.5` AUROC gain) with a `FIT`/`DEV-S`-fitted **conflict-gated scalar logit offset** converts `dPosRec = +0.000` into genuine **positive-class recall & decision recovery** while keeping `no_cue` untouched.
- **Strict Anti-Leakage Fitting (`FIT` 5-fold OOF + `DEV-S` saved `D3` logits only — zero `SCREEN` contact):**
  1. **`L`-Layer Conflict Gate (`FIT` `d{L}_pre_answer` only):**
     - Using `P5_D2_LOCALIZE_RELEASE_<M>` `fit` `d{L}_pre_answer` and `plan["e38"]["fit_folds"]` (5 image-grouped folds), fits a 4-language pooled logistic detector $g_{\text{conf}}(h_L) = P(\text{contradictory} \mid h_L)$ (`C = 1.0`, `no_cue + consistent` = `0`, `contradictory` = `1`).
     - Selects gate threshold $\tau_{\text{conf}}$ strictly on **5-fold out-of-fold `FIT` predictions** as the lowest threshold achieving `<= 5%` false-trigger rate on `FIT` `no_cue` rows (also logs `<= 1%` sensitivity cutoff). Refits $g_{\text{conf}}$ on full `FIT`.
  2. **Scalar Cue-Sign Logit Offsets (`DEV-S` saved `D3` logits only):**
     - Reads the winning `D3` `DEV-S` rescued logits (`truth_steer(L, 8.0)` chunks from `P5_D3_RESCUE_RELEASE_<M>` `dev_s_lock`) and baseline `DEV-S` `no_cue` logits.
     - Fits **two scalar offsets** (shared across all 4 languages and 14 categories to prevent overfitting; also records a per-category diagnostic separately):
       - $\Delta b_{\text{absent}}$ (added to `yes_minus_no` when `cue == False` / `"absent"`),
       - $\Delta b_{\text{present}}$ (added to `yes_minus_no` when `cue == True` / `"present"`),
       each chosen by 1D grid search on `DEV-S` `contradictory` maximizing macro **balanced accuracy** (with macro F1 companion) at decision threshold `z' > 0` (`Yes` iff `yes_minus_no + Δb > 0`).
- **Paired `SCREEN` Evaluation (`(2000, 360)` bootstrap across `en, hi, bn, te` and `Indic − En`):**
  1. **Balanced Overlap Cohort (`e38.screen_visual_fallback`, `<= 2,688` cells/arm — has BOTH `D2-A` `d{L}_pre_answer` AND `D3` `rescue`/`random`/`neutral` logits):**
     - Evaluates 5 matched decision arms:
       - `baseline` (unmodified `E38` constrained decision `z > 0`),
       - `d3_raw` (`D3` `truth_steer(L, 8.0)` at `z > 0`),
       - `unconditional_offset` (`D3` `truth_steer + Δb_cue` on all cued rows),
       - **`conflict_gated_offset`** (apply `D3` `truth_steer + Δb_cue` iff $g_{\text{conf}}(h_L) > \tau_{\text{conf}}$, else keep unmodified baseline `z`),
       - **`random_ctrl_offset`** (`D3` matched-norm random logits + identical `Δb_cue`, verifying that recall & balanced-accuracy gains are **causally specific to `truth_steer`** and not a trivial shift-everything-to-Yes artifact!).
     - Reports `positive_recall`, `negative_specificity`, `balanced_accuracy`, `macro_f1`, `conditional_flip_reduction`, `gate_trigger_rate` (on `no_cue`, `consistent`, `contradictory`), and `no_cue` exact invariance (`Δbalanced_accuracy`, `ΔFPR`).
  2. **Full `SCREEN` Cohort (`<= 20,160` cells):**
     - Evaluates `unconditional_offset` vs. `baseline` and `d3_raw` across all 360 images × 14 categories × 4 languages.
- **Output:** `phase5/track_e/results/e1_offset/<model>/<run_id>/` (`kind="p5_e1_offset"`, `schema="phase5.e1.offset.v1"`), printed `P5_E1_OFFSET_<MODEL>`.

---

## 3. Acceptance & Test Checklist

1. **`tests/test_phase5_e1_readout_geometry.py`:** Synthetic `lm_head` + `final_norm` cosine parity (`||w_eff|| == 1`, exact alignment ratio, exact 3-regime `pos`/`neg` readback from fixture `P5_B3_E38`).
2. **`tests/test_phase5_e1_offset_recovery.py`:** Zero-`SCREEN`-leakage guard during `FIT` 5-fold OOF gate calibration and `DEV-S` offset selection, exact `no_cue` invariance when gate is closed (`g_conf <= tau`), and matched-offset `random_ctrl_offset` specificity contrast.

## 4. Geometry checkpoint and rerun

Qwen geometry completed at `phase5/track_e/results/e1_geometry/qwen/20261205T071629Z-344addad9d5f40ce914ab61030df404b/_COMPLETE.json` with SHA-256 `90544c56d691f8a4a6e00fb8ab12f59e0d4ec2aebeed3429d3706391b7d94d43`.

The updated E1-A notebook uses `phase5-e1-geometry-fix-848b9a8d6303.zip`. The worker uses the stored output tensor when present. Otherwise it resolves text-config defaults with Transformers 4.57.6 and requires effective weight tying before reading the text embedding rows. Rerun the affected model on CPU from setup.

| Receipt | Path | SHA-256 |
|---|---|---|
| `P5_E1_GEOM_AYA` | `phase5/track_e/results/e1_geometry/aya/20261205T073059Z-df45a20b4e094e269d624a68ffbc54f8/_COMPLETE.json` | `d687108c7e0e121fcb1e2b68c9ffeff352cb880c31cdaa9d7c4344b28f7f3a33` |
| `P5_E1_GEOM_GEMMA` | `phase5/track_e/results/e1_geometry/gemma/20261205T073612Z-61e03c46a1e24381a4029f126f411185/_COMPLETE.json` | `56176b96e058ea139a8c5a1834474a6da246439b2cb8800a87bdc866f2f3263d` |
| `P5_E1_OFFSET_QWEN` | `phase5/track_e/results/e1_offset/qwen/20261205T075023Z-4c8f42bba1bb45b681027ee0776cddb4/_COMPLETE.json` | `fa2f7b20e962a69d9190c31628424b727d62925aa78402b45b4dcbe415e8da8f` |
| `P5_E1_OFFSET_AYA` | `phase5/track_e/results/e1_offset/aya/20261205T082649Z-7b952c0638ca4b95bac21b8a54b891d5/_COMPLETE.json` | `4a6b6a3d0656018ba3c49b9200af3e42a7d2547f2e63a4ed10022477fe9d9bad` |
| `P5_E1_OFFSET_GEMMA` | `phase5/track_e/results/e1_offset/gemma/20261205T084215Z-798e7ca529c040498704ac99ae1cab89/_COMPLETE.json` | `fe5f60085fa00579fc921adc160b0e174a932a3cff6072296130a2359e27b157` |

The E1-B notebook must load `phase5-e1-offset-json-fix-3c7331903bf5.zip` from setup. This release serializes DEV-S neutral counts as native Python integers and retains the sparse-category diagnostic fix.

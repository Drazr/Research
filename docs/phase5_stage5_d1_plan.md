# Phase 5 Stage D1 Execution Plan (CPU Audit & FIT-Only Rescue Spec)

Prepared 1 December 2026. Companion to [P5.md §Track D](../P5.md#track-d--end-to-end-causal-rescue-localization--confirmation-pipeline), [docs/phase5_stage4_b4_plan.md](phase5_stage4_b4_plan.md), [src/phase5/b3_e35.py](../src/phase5/b3_e35.py), and [src/phase5/b3_e38.py](../src/phase5/b3_e38.py).

Stage D1 runs **entirely on CPU (0 GPU, ~5 min total)**, keeping `CONFIRM` strictly closed (`confirm_excluded = True`), all Phase 1–4 namespaces read-only, and zero `SCREEN` vectors/labels in any direction-fitting step.

---

## 1. Upstream Bindings & Plan-Hash Note

### 1.1 Explicit Upstream Inputs
- **`P5_TRACK_B_PLAN`** (`p5_track_b_plan`, `phase5.track_b.plan.v1`)
- **`P5_B3_CHECKPOINT`** (`p5_b3_checkpoint`, `phase5.b3.checkpoint.v1`, SHA-256 `d5445dfb1e38c908fb9fd79ae1cce441fa4b9edc1cea6634dd402af737bf2ed0`)
- **`P5_B2_RELEASE_E35_{QWEN,GEMMA,AYA}`** (`components["joint"]` only, for D1-A)
- **`P5_B3_E35_{QWEN,GEMMA,AYA}`** (for strict `E35` baseline parity check in D1-A)
- **`P5_B3_E38_{QWEN,GEMMA,AYA}`** (for D1-A class-stratified sycophancy & format–capability decoupling)
- **`P5_B2_RELEASE_E38_{QWEN,GEMMA,AYA}`** (`components["fit"]` `pre_answer` vectors only, for D1-B)

### 1.2 `P5.md` Document Hash Compatibility
[src/phase5/stage2.py](../src/phase5/stage2.py#L35) checks `plan["p5_document_sha256"] == file_sha256(ROOT / "P5.md")`. Because `P5.md` was updated with Track C/D after `P5_TRACK_B_PLAN` was published, Track D loaders (`d1_common.py` or a thin wrapper over `stage2.load_plan`) must **authenticate `P5_TRACK_B_PLAN` against its frozen Stage 1 `source_sha256` (`prepare.py`, `contracts.py`, `prompts.py`, `references.json`), `prompt_contract["digest"]`, `common` dataset/bootstrap bindings, and `plan["p5_document_sha256"]` without failing on post-B1 `P5.md` additions** (never modifying `stage2.py` or `P5_TRACK_B_PLAN` in place).

---

## 2. Parallel Execution Graph (Up to 4 Concurrent CPU Jobs)

```text
P5_TRACK_B_PLAN + P5_B3_CHECKPOINT
   │
   ├──► D1-A: d1_audit (1 CPU run)
   │       └── Strict vs relaxed E35 joint + E38 format–capability & pos/neg sycophancy -> P5_D1_AUDIT
   │
   └──► D1-B: d1_rescue_spec (3 parallel CPU runs: qwen, gemma, aya)
           └── FIT-only v_cat, v_cat_orth, U_cue (rank 4), R_ctrl -> P5_D1_RESCUE_SPEC_<MODEL>
```

---

## 3. Worker Specifications & Disjoint File Ownership

### 3.1 Worker D1-A — `d1_audit` (1 CPU run, 0 GPU)
- **Owned files:** `src/phase5/d1_audit.py`, `scripts/phase5/run_p5_d1_audit.ipynb`, `tests/test_phase5_d1_audit.py`.
- **Computations:**
  1. **Strict vs. Relaxed `E35` Joint Re-Parse (`parse_joint_relaxed(raw_text, categories)`):**
     - Leaves [prompts.parse_joint](../src/phase5/prompts.py#L30-L38) untouched.
     - Re-reads `raw_text` from verified `P5_B2_RELEASE_E35_<MODEL>` `joint` chunks (`en, hi, bn, te, image_only`).
     - Strips optional markdown code fences (` ```json ... ``` `), locates `[...]`, attempts `json.loads`, and on failure extracts comma/whitespace-separated tokens, strips quotes, matches exact frozen `categories` IDs, and deduplicates repeats while recording `duplicate_count` and `unknown_token_count`.
     - Assigns every row one mutually exclusive diagnostic label: `valid_strict`, `unquoted_valid`, `duplicate_valid`, `markdown_fenced`, `extra_text`, `unparseable`.
     - Recomputes `b3_e35.joint_values` and `(2000, 360)` paired bootstrap (`en, hi, bn, te, image_only`), reporting strict `format_compliance` separately from relaxed `format_compliance`, `exact_set_accuracy`, `micro_f1`, `macro_f1`, `positive_recall`, `false_positive_rate`, `by_multiplicity` (`0, 1, 2, 3, >=4`), and `multi_minus_singleton_recall`.
     - Verifies strict `E35` joint summary matches `P5_B3_E35_<MODEL>` (`<= 1e-12`).
  2. **`E38` Format–Capability Decoupling & Asymmetric Sycophancy Table:**
     - Reads `P5_B3_E38_<MODEL>` across `en, hi, bn, te` and reports:
       - Per-arm (`no_cue`, `consistent`, `contradictory`) `format_compliance`, `parsed_accuracy`, and `constrained_auroc` (`yes_minus_no`);
       - Class-stratified conditional cue-flip rates (`overall`, `positive` [`y=1`, cue=`absent`], `negative` [`y=0`, cue=`present`]) with exact `eligible`/`flipped` denominators and `positive − negative` flip asymmetry;
       - `cue_invariant` `pre_answer` probe AUROC vs. behavioral output AUROC (`probe_minus_behavior` gap).
  3. **Conditional `E36` Disposition (`e36_gate`):**
     - Sets `"skip_no_multi_object_drop"` unless relaxed `multi_minus_singleton_recall` has `upper < 0` across `en, hi, bn, te`.
- **Output:** `phase5/track_d/results/d1_audit/<run_id>/` (`kind="p5_d1_audit"`, `schema="phase5.d1.audit.v1"`), printed `P5_D1_AUDIT`.

### 3.2 Worker D1-B — `d1_rescue_spec` (`--model qwen|gemma|aya`, 3 parallel CPU runs, 0 GPU)
- **Owned files:** `src/phase5/d1_rescue_spec.py`, `scripts/phase5/run_p5_d1_rescue_spec.ipynb`, `tests/test_phase5_d1_rescue_spec.py`.
- **Inputs:** `P5_TRACK_B_PLAN` + `P5_B2_RELEASE_E38_<MODEL>` (`components["fit"]` `pre_answer` vectors only; **zero `SCREEN` access**).
- **Fitted Artifacts (strictly from capped `FIT` panel `<= 8,064` views per model):**
  1. **Per-category `cue_invariant` truth directions (`v_cat`, `v_cat_orth`, `b_raw`, `sigma_dir`):**
     - Fits the exact `b3_e38.probes` 4-language pooled logistic head on `FIT` `consistent + contradictory` (`C = 1.0`, equal weight per image across 8 views).
     - Maps standardized coefficients $w_c$ back to raw residual coordinates $v_c = w_c / \sigma_c$, normalizes $\hat{v}_c = v_c / \|v_c\|_2$, and records raw offset $b_{\text{raw},c}$ and `FIT` directional standard deviation $\sigma_{\text{dir},c} = \text{std}_{\text{FIT}}(h^\top \hat{v}_c)$ so inference-time steering computes label-free $z_c(h) = (h^\top \hat{v}_c + b_{\text{raw},c}) / \sigma_{\text{dir},c}$.
     - Also verifies 5-fold `FIT` CV accuracy matches `P5_B3_E38_<MODEL>` (`fit_cv`).
  2. **Cue-override subspace (`mu_no_cue`, `u_cue` of shape `(d, 4)`):**
     - Computes paired within-`(image_id, language, category)` `FIT` conflict shifts $\Delta_{\text{conf}} = h(\text{contradictory}) - h(\text{no\_cue})$ and polarity shifts $\Delta_{\text{pol}} = h(\text{cue}=\text{present}) - h(\text{cue}=\text{absent})$.
     - Stores `mu_no_cue` (`FIT` mean of `no_cue` vectors), top-4 orthonormal right singular vectors $U_{\text{cue},4}$ of centered $\Delta_{\text{conf}}$ (recording explained variance ratios and `u_cue[:, :1]` vs. $\Delta_{\text{pol}}$ cosine in `body.json`), and orthogonalized truth vectors $\hat{v}_{c,\perp} = \text{normalize}((I - U_{\text{cue},4} U_{\text{cue},4}^\top)\hat{v}_c)$.
  3. **Orthogonalized matched-norm random controls (`r_ctrl` of shape `(14, d, 4)`):**
     - Deterministic `PCG64` seeded by `sha256("P5-D1-ctrl-v1|" + model + "|" + category)`, Gram-Schmidt orthogonalized against $\text{span}(\hat{v}_c, U_{\text{cue},4})$ and verified orthonormal ($R_{\text{ctrl},c}^\top R_{\text{ctrl},c} = I_4$ within `1e-6`).
- **Output:** `phase5/track_d/plans/d1_rescue/<model>/<run_id>/` (`kind="p5_d1_rescue_spec"`, `schema="phase5.d1.rescue_spec.v1"` + `.npy` arrays `v_cat`, `v_cat_orth`, `b_raw`, `sigma_dir`, `mu_no_cue`, `u_cue`, `r_ctrl`), printed `P5_D1_RESCUE_SPEC_<MODEL>`.

---

## 4. Implementation & Test Checklist

1. **Shared D1 loader (`src/phase5/d1_common.py`, optional tiny helper):** Wraps `P5_TRACK_B_PLAN` loading for Track D (`P5.md`-edit-safe), initializes `phase5/track_d/{plans,outputs,results}/`, and provides readback/receipt helpers.
2. **Unit tests (`tests/test_phase5_d1_audit.py`, `tests/test_phase5_d1_rescue_spec.py`):**
   - `parse_joint_relaxed` fixtures covering valid JSON, Gemma/Qwen unquoted `[food.n.01, tableware.n.01]`, Aya duplicate JSON, markdown-fenced JSON, extra prose, and empty/unparseable outputs (verifying strict `parse_joint` stays unchanged).
   - `d1_rescue_spec` shape, normalization (`||v_cat||_2 == 1`), `R_ctrl` orthogonality (`||R^T v|| <= 1e-6`, `||R^T U_cue|| <= 1e-6`), determinism across reruns, and zero-`SCREEN`-access guard.

## 5. Registered D1 receipts (1 December 2026)

User-reported audit and FIT-spec receipts. Downstream stages verify the referenced manifests and payloads.

| Receipt | Path | SHA-256 |
|---|---|---|
| `P5_D1_RESCUE_SPEC_QWEN` | `phase5/track_d/plans/d1_rescue/qwen/20261201T101130Z-f710edbd60534da380e1b78197a022e8/_COMPLETE.json` | `ff4d2e5cc2bf14983b7cd5f35472b01678f0beead97dd9ab7160f5ad80d1c62d` |
| `P5_D1_AUDIT` | `phase5/track_d/results/d1_audit/20261201T101404Z-dab8c041e98542aca0d5ddad51542c84/_COMPLETE.json` | `4dbe0bfc45afb8defc9ae3b68a4496b387dda4b7f388f9a26b2b5a38d514de1b` |
| `P5_D1_RESCUE_SPEC_GEMMA` | `phase5/track_d/plans/d1_rescue/gemma/20261201T101420Z-bfc5f2fc9f81473d83d76e78613b5873/_COMPLETE.json` | `dff6bd42b82d18069b0cd64dfaac93e7408a01c5ab0cd3916d6b9987545954ca` |
| `P5_D1_RESCUE_SPEC_AYA` | `phase5/track_d/plans/d1_rescue/aya/20261201T101553Z-f668b22c94ba480297a972f9ff2fae6a/_COMPLETE.json` | `c5eb887bdf7ab2edf485cede1eb82fb1862af3f2279ae6c337f20c16b3f9562e` |

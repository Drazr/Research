# Phase 5 Stage A2 & Stage B2 Execution Plan

Prepared 26 November 2026. Companion to [P5.md](../P5.md) and [src/phase5/prepare.py](../src/phase5/prepare.py).

This specification finalizes the architecture, shared interfaces, artifact schemas, file ownership, and per-worker execution contracts for **Track A Stage A2** (15 parallel CPU runs) and **Track B Stage B2** (9 core parallel L4 GPU runs + optional `B2-3d`), ready to bind `P5_TRACK_A_PLAN` and `P5_TRACK_B_PLAN` receipts once A1 and B1 finish.

---

## 0. Authoritative Stage 1 Bindings (`src/phase5/`)

All A2 and B2 code imports frozen Stage 1 constants and loaders rather than redefining them:
- **Constants & deterministic partitions:** [src/phase5/contracts.py](../src/phase5/contracts.py) (`MODELS`, `LANGUAGES`, `AYA`, `NAMESPACES`, `GATES`, `FOLD_SEED`, `CUE_SEED`, `fit_folds`, `balanced_cells`).
- **Prompts & strict parsers:** [src/phase5/prompts.py](../src/phase5/prompts.py) (`BINARY_TOKENS = 8`, `JOINT_TOKENS = 256`, `PREFIXES`, `prompt`, `parse_binary`, `parse_joint`, `continuation_ids`, `fixtures`).
- **Pinned upstream refs:** [src/phase5/references.json](../src/phase5/references.json) (`e07`, `e23`, `e31`, `e46`, `aya`, `e12`, `e41`).
- **Plan schemas:**
  - `P5_TRACK_A_PLAN` (`kind="p5_track_a_plan"`, `schema="phase5.track_a.plan.v1"`): carries `common`, `lanes`, `gates`, `fit_folds`, `fold_seed`, `fold_rules`.
  - `P5_TRACK_B_PLAN` (`kind="p5_track_b_plan"`, `schema="phase5.track_b.plan.v1"`): carries `common`, `models`, `aya`, `tokenizer_fixtures`, `fit_smoke_seed_rows`, `lanes`, `prompt_contract`, `e38`, `expected_coverage`, `e36`, `parity_references`, `l4_smoke`.

**Invariants enforced across both tracks:**
1. `CONFIRM` split rejected before any IO, tokenization, extraction, or scoring (`confirm_excluded = True`).
2. Zero writes outside `PHASE1_ROOT/phase5/track_a/` (Track A) and `PHASE1_ROOT/phase5/track_b/` (Track B).
3. Frozen `SCREEN` image order (`common["ids"]["SCREEN"]`, 360 images), 14 primary categories (`common["categories"]`), unknown cell (`6a20677eee04fd08`, `plant.n.02 = null`), and `(2000, 360)` bootstrap (`PCG64(2026111804)`, `counts_input_sha256`).
4. Explicit-ref resume only (verify `kind`, `schema`, `plan_sha256`, `model`, `worker`, and all payload hashes before reuse; never scan directories for "latest").

---

## 1. Track A · Stage A2 Detailed Plan (CPU)

### 1.1 Stage A2 Foundation (`src/phase5/a2_common.py` + `src/phase5/a2_reduce.py`)

Implement one lightweight shared Track A2 foundation before fanning out the 7 worker modules:
1. **Plan loader (`load_a_plan(root, plan_ref, *, worker, model)`):**
   - Authenticates `P5_TRACK_A_PLAN` (`_COMPLETE.json` + `body.json` SHA-256 + `p5_track_a_plan` kind + `phase5.track_a.plan.v1` schema).
   - Verifies `lanes[model][worker]["status"]` (`"ready"` or `"fit_only"` for `aya/dir5_consistency_probe`); fails closed on `"blocked"` without Drive scanning.
   - Binds `bind_phase1(root, protocol)` once per session via `common["stage4_release"]` and verifies `dataset`, `stage4_plan`, `stage3_registry`, `model_plans`, and `bootstrap` digests match `common`.
2. **Shared bootstrap & interval kernel:**
   - Reuses `src/stage4/metrics.py` (`probabilities`, `binary_metrics`, `bootstrap_counts`, `bootstrap_binary_metrics`, `fixed_macro`, `bootstrap_interval`, `paired_image_alignment`, `support_status`).
   - Enforces `GATES["draws_min"] = 1900`, `GATES["class_min"] = 20`, and linear 2.5th/97.5th percentiles over valid draws only.
   - Provides deterministic orthonormal control generator `random_orthogonal_bases(dim, rank, n_controls=8, seed_key=...)` keyed by `P5-A2-controls-v1|<model>|<setting>|<rank>` so `dir2_e33_langid` and `dir4_nuisance_subspace` share the exact 8-control averaging protocol.
3. **Shared nested 5-fold `FIT` teacher/OOF cache (`a2_fit_oof.py`, optional producer for E20 + E13):**
   - Look at `P5.md` §A2: `dir1_logit_norm_e20` and `dir4_e13_imitation` can share a keyed per-model `FIT` out-of-fold logit artifact if both run on identical `FIT` rows (`image_caption`, midpoint `L/2`, `last_caption`/`caption_mean`), `fit_folds`, and `fold_rules` (`C ∈ {0.01, 0.1, 1.0, 10.0}` reselected on the inner 4 folds by macro AUROC with smaller-C tie break).
   - Store under `phase5/track_a/checkpoints/fit_oof/<model>/<run_id>/` (`kind="p5_a2_fit_oof"`, `schema="phase5.a2.fit_oof.v1"`), or let each worker compute/cache independently when run standalone.
4. **Shared A2 directory pre-init & reducer (`a2_reduce.py`):**
   - Pre-creates `<subdir>/<worker>/<model>/` leaf parents cleanly under `phase5/track_a/` (or creates with `exist_ok=True` on unique leaf paths) and reduces completed per-`(worker, model)` `p5_a2_lane_result` markers into `P5_A2_ROUTING` (`phase5/track_a/plans/<run_id>/`, `kind="p5_a2_routing"`, `schema="phase5.a2.routing.v1"`).

### 1.2 Shared Stage A2 Output Schema (`p5_a2_lane_result`)

Every A2 worker publishes one readback-verified completion bundle under `phase5/track_a/results/a2/<worker>/<model>/<run_id>/` (`kind="p5_a2_lane_result"`, `schema="phase5.a2.result.v1"`):
- `plan_ref`, `plan_sha256`, `worker`, `model`, `lane_status` (`"evaluated"` | `"fit_only"` | `"blocked"`).
- `upstream_refs` (all consumed Stage 2/3/4, Phase 2/3, and `AYA_FEATURES`/`AYA_HEADS` markers).
- `parity_checks`: exact tolerance checks (e.g., `max_abs_diff <= 1e-12`) against published Stage 4 / E23 / E41 / E46 / E12 references.
- `primary_gate_contrasts`: point estimate, 95% CI `[lower, upper]`, `valid_draws`, support counts, threshold check, and `decision` (`"advance"` | `"park"` | `"inconclusive"` | `"blocked"` | `"fit_only"`).
- `descriptive_panels`: secondary depths/poolings/languages/controls (explicitly labeled descriptive).
- Printed handoff token: `P5_A2_RESULT_<WORKER>_<MODEL> = {"path": ..., "sha256": ...}`.

### 1.3 Parallel Worker Specifications & File Ownership (7 Workers, Disjoint Files)

All 7 workers run concurrently per `--model`; coding can split across disjoint files below:

| Worker | Owned files (`src/phase5/`, `scripts/phase5/`, `tests/`) | Key inputs from `P5_TRACK_A_PLAN` | Parity baseline (`<= 1e-12`) | Primary Go/No-Go estimand & output |
|---|---|---|---|---|
| **A2-1 `dir2_source_stratify`** | `a2_dir2_stratify.py`, `run_p5_a2_dir2_stratify.ipynb`, `test_phase5_a2_dir2_stratify.py` | `e23` (`analysis`, `predictions_ref`, `stage4_authentic_block_refs`), `stage4_scores`, `e03` | Reproduce overall `E02` & `E23` summary macros | Paired `Indic_non_diag − En` on receiving Indic contexts (`>= +0.015` AUROC `E02` or `>= +0.02` `E23`, CI lower `> 0`) |
| **A2-2 `dir2_e33_langid`** | `a2_dir2_e33.py`, `run_p5_a2_dir2_e33.ipynb`, `test_phase5_a2_dir2_e33.py` | Stage 2 `FIT`/`DEV-S`/`SCREEN` (4 depths × 2 pools × 2 conds), Stage 3 `E01`/`E04` heads | Reproduce `E01`/`E04` unmodified `SCREEN` AUROCs | Raw-basis 3D `U_lang`; midpoint `last_caption` `(En→Indic gain over ctrl) − (Indic→En gain) >= +0.015` AUROC, CI lower `> 0` |
| **A2-3 `dir4_nuisance_subspace`** | `a2_dir4_subspace.py`, `run_p5_a2_dir4_subspace.ipynb`, `test_phase5_a2_dir4_subspace.py` | Stage 2 midpoint `image_caption` `last`+`mean` (`FIT`/`DEV-S`/`SCREEN`), Stage 3 heads/scalers, Stage 4 4-cell logits | Reproduce Stage 4 4-cell anchor AUROCs | `DEV-S` rank `k ∈ {1,4,8,16}`; removal recovery `>= 50%` (`> ctrl`) + add-back (`loss_mean >= 0.015`, `loss_mean − loss_last >= 0.015`, `> ctrl`) + `E10` CKA/cosine |
| **A2-4 `dir4_e13_imitation`** | `a2_dir4_e13.py`, `run_p5_a2_dir4_e13.ipynb`, `test_phase5_a2_dir4_e13.py` | `fit_folds`, `fold_rules`, Stage 2 midpoint `caption_mean`, `e12` (`analysis`, `maps_ref`, `predictions_ref`) | Reproduce `E12` `identity`/`Procrustes`/`Ridge` `SCREEN` AUROCs | PCA-64 OOF source-score imitation student (`DEV-S` soft-CE `C`); `E13 − Procrustes >= +0.015` & `E13 − Ridge >= −0.005` lower bound |
| **A2-5 `dir1_logit_norm_e20`** | `a2_dir1_calib.py`, `run_p5_a2_dir1.ipynb`, `test_phase5_a2_dir1.py` | `e11`/`e17`/`e41` refs, Stage 2 `FIT`/`DEV-C`/`SCREEN` (`L/2`, `L`, both pools), `fit_folds` | Reproduce `E41` `E11_diag+source_dev_c` & `target_dev_c` NLL/AUROC | Midpoint `caption_mean` `>= +0.01` NLL over `logit_norm` (`> 0` CI) & `> 0` or `±0.01` vs `target_dev_c`; pooled `E20` correctness AUROC (`>= +0.015`, `>= 20` distinct imgs/outcome) |
| **A2-6 `dir5_e46_concordance`** | `a2_dir5_concordance.py`, `run_p5_a2_dir5_concordance.ipynb`, `test_phase5_a2_dir5_concordance.py` | `e46` (`plan`, `synthesis`, `<model>`), `e07`, `e46.blocks` (`changed` + `draw0`) | Reproduce `E46` `W`, `B`, `B − W`, `error` | Outside-pair joint directional flip excess (`between − within >= +0.02`, CI lower `> 0`, `>= 10` flips & nonflips/head) |
| **A2-7 `dir5_consistency_probe`** | `a2_dir5_consistency.py`, `run_p5_a2_dir5_consistency.ipynb`, `test_phase5_a2_dir5_consistency.py` | Midpoint `caption_mean` `FIT`/`DEV-S`/`SCREEN` (`qwen`/`gemma`); `AYA_FEATURES` (`aya` `fit_only`) | Match `λ=0` 3-source pooling baseline | LOLO `λ ∈ {0, 0.01, 0.1, 1}` on `DEV-S`; `SCREEN` `B` reduction `>= 0.02` vs `λ=0` & same-label diff-img ctrl, `AUROC`/`acc >= −0.01` |

### 1.4 Notebook & Runtime Contract (Colab CPU)

Every A2 worker notebook uses the standard 4-cell structure (`CODE_REF`, `PHASE1_ROOT`, `MODEL = 'qwen' | 'gemma'` [`| 'aya'` for `dir5_consistency_probe`], `P5_TRACK_A_PLAN` ref, optional `RESUME_REF = None`, pinned `requirements-stage2-cpu.txt`, single BLAS/OpenMP thread, JSON-line progress events).

---

## 2. Track B · Stage B2 Detailed Plan (L4 GPU)

### 2.1 Stage B2 Shared Adapter & Smoke Foundation (`src/phase5/b2_adapter.py` + `src/phase5/b2_smoke.py`)

Implement one shared P5-local GPU foundation (without touching `src/models/registry.py`, `src/models/hf.py`, or `src/models/spans.py`, so `execution_fingerprint` hashes of Phase 1–3 stay immutable):
1. **Unified P5 Adapter Dispatch (`create_p5_adapter(model, model_cfg, root)`):**
   - `qwen` & `gemma`: wraps `src.models.registry.create_adapter(model, model_cfg, root)` and adds P5 behavioral/hook methods:
     - `render_prompt(model_input, prompt_text, condition)`: builds exact image+text or text-only processor inputs (`add_generation_prompt=True` for E35/E38; `add_generation_prompt=False` for `Caption:\n` Aya parity).
     - `forward_next_token_and_state(inputs, *, midpoint_depth, capture_visual_positions=None, capture_last_prompt=True)`: single `inference_mode()` pass returning first-token vocabulary logits (`Yes`/`No` IDs verified after image expansion), midpoint last-non-padding prompt hidden state (`<f4`), optional midpoint `decoder_visual_mean` (`<f4`), and optional KV cache (`past_key_values`) so greedy continuation reuses the exact scored prompt forward!
     - `greedy_generate(inputs, *, max_new_tokens, past_key_values=None, first_token_logits=None)`: deterministic `do_sample=False` decoding (`8` tokens binary, `256` tokens joint).
   - `aya` (`p5_aya`): wraps [src/postlim/aya_setup.py](../src/postlim/aya_setup.py) (`AyaVisionForConditionalGeneration`, `revision = d7601ac8fd3baf6f59c5fc9514c618ef0f24268f`, `midpoint = 16`, `bfloat16`, `eager`, `use_safetensors=True`, `trust_remote_code=False`), exposing the exact same interface plus multi-depth `E31` visual/attention hooks and `image_only` encoder hook (`B2-3d`).
2. **Mandatory Per-Lane L4 `FIT` Smoke Gate (`run_b2_smoke(...)`):**
   - Runs at the start of every B2 worker runtime before opening `SCREEN` or `DEV-C`.
   - Builds B1's `fit_smoke_seed_rows` (`en, hi, bn, te`, `image_only`, binary, joint, both cue signs) **plus** the CPU-identified longest eligible `FIT` sequence and max visual-token count for that worker's exact prompt recipe.
   - Verifies:
     - `prompts.continuation_ids` after actual image expansion matches B1's `tokenizer_fixtures` prefix & token IDs (or explicitly logs `first_token_supported=False` while keeping generation supported).
     - Prompt pre-answer position equals the exact last non-padding token before generation (`attention_mask` check).
     - `parse_binary` and `parse_joint` handle real model outputs alongside fixture error/refusal cases.
     - Repeat determinism on first/last smoke rows (`atol, rtol` matching model config).
     - **Aya `B2-3b` memory & attention guard:** Measures `torch.cuda.max_memory_reserved()` on the longest `FIT` sequence with `use_cache=False`, requiring `>= 2.0 GiB` free headroom on the 24 GiB L4; tests layer-by-layer attention summary capture vs. `output_attentions=True` and verifies total mass `|sum(att_partitions) - 1.0| <= 0.02` and float32 `vec3` sum `<= 1e-4`.
   - Publishes `phase5/track_b/plans/smoke_<lane>_<model>_<run_id>/_COMPLETE.json` (`kind="p5_b2_smoke"`, `schema="phase5.b2.smoke.v1"`). Bulk execution is blocked if smoke fails (`B2-3b` keeps `visual_mean` valid if attention is marked `blocked`).

### 2.2 Detailed Lane Contracts (9 Core Jobs + Optional `B2-3d`)

All bulk jobs write 32-image (or 32-pair / 256-prompt) deterministic chunks under disjoint paths, emit streaming JSON progress (`chunk`, `throughput`, `peak_vram_gib`), support explicit-ref chunk resume, and publish `P5_B2_RELEASE_<LANE>_<MODEL>` (`kind="p5_b2_release"`, `schema="phase5.b2.release.v1"`):

1. **Lane `B2-1` — `b2_e35_gpu.py` (`--model qwen|gemma|aya`, 3 parallel L4 jobs):**
   - *Scope:* `360` `SCREEN` images × 5 contexts (`en, hi, bn, te, image_only`) × 14 categories (**25,200** binary prompts) + `360 × 5` (**1,800** joint prompts).
   - *Execution:* On captioned binary rows (`20,160` upper bound), capture in **one forward**: (i) `Yes`/`No` first-step logits (`<f4`), (ii) greedy 8-token continuation + strict `parse_binary` status, (iii) **one midpoint last-non-padding prompt hidden vector** (`<f4`, `shape=(n_rows, hidden_dim)`), and (iv) either visual alias metadata (if `FIT` parity against `E31`/`B2-3b` verified) or `decoder_visual_mean` only on `e38.screen_visual_fallback` rows (`<= 2,688` rows). On `image_only` binary (`5,040`) and all `joint` (`1,800`, `max_new_tokens=256`) rows, store behavior outputs (`raw_text`, `parsed`, `first_token_logits` for binary) and **zero** hidden vectors.
   - *Outputs:* Behavior shards under `phase5/track_b/outputs/b2/e35/<model>/<run_id>/`; neutral pre-answer features under `phase5/track_b/features/b2/e35_neutral/<model>/<run_id>/` (independent sub-release so `B3 score_e38` can consume neutral as soon as captioned binary finishes).

2. **Lane `B2-2` — `b2_e38_gpu.py` (`--model qwen|gemma|aya`, 3 parallel L4 jobs):**
   - *Scope:*
     - `SCREEN` cued: `360` images × `4` languages × `14` categories × `2` cues (`consistent`, `contradictory`, skipping `plant.n.02` unknown cell `6a20677eee04fd08`) = up to **40,304–40,320** forwards (`no_cue` is **not** re-run on `SCREEN`; owned by `B2-1`).
     - `FIT` capped panel: `e38.fit_panels` (`<= 24+24` per category × 14 × 4 = `<= 2,688` neutral + `<= 5,376` cued = up to **8,064** forwards).
   - *Execution:* Identical prompt/answer-boundary/continuation/greedy-8-token/midpoint-last-prompt-vector capture as `B2-1` (plus `decoder_visual_mean` on `e38.screen_visual_fallback` rows if alias parity failed).
   - *Outputs:* Behavior + pre-answer features under `phase5/track_b/outputs/b2/e38/<model>/<run_id>/` and `phase5/track_b/features/b2/e38/<model>/<run_id>/`.

3. **Lane `B2-3a` — `b2_aya_midpoint.py` (`--model aya`, 1 L4 job — priority for Track A A3):**
   - *Scope:* Canonical draw-0 `DEV-C` (`180 × 4 = 720` views/cond) and `SCREEN` (`360 × 4 = 1,440` views/cond) × `2` conditions (`image_caption`, `caption_only`) at Aya midpoint (`block 16`), capturing `last_caption` and `caption_mean` (`<f4`) in one forward pass per view (`<= 4,320` total forwards).
   - *Parity & split publication:* Run `FIT` parity check against `AYA_FEATURES` (`atol=0, rtol=0` or exact bfloat16/float32 repeat tolerance) before bulk; **publish each `(split, condition)` release independently** (`dev_c/image_caption`, `screen/image_caption`, `dev_c/caption_only`, `screen/caption_only`) under `phase5/track_b/features/b2/aya_midpoint/` so Track A Stage A3 consumes `DEV-C`/`SCREEN` immediately without waiting for `caption_only` or `B2-3b/c`.

4. **Lane `B2-3b` — `b2_aya_e31.py` (`--model aya`, 1 L4 job):**
   - *Scope:* Canonical draw-0 `SCREEN` `image_caption` (`1,440` views) across Aya's 4 scheduled relative decoder depths (`ceil(L/4), ceil(L/2), ceil(3L/4), L` where `L = len(blocks)`).
   - *Execution:* Captures `decoder_visual_mean` (`<f4`) at all 4 depths, plus (where the smoke memory guard passes) `attention_from_last_caption` and `attention_from_caption_mean` 3-partition summaries `[image_pos, caption_pos, other_pos]` (`<f4`, `shape=(3,)`). If `output_attentions` fails the 2 GiB headroom check, records `attention_status="blocked"` while still publishing `decoder_visual_mean`.
   - *Outputs:* `phase5/track_b/features/b2/aya_e31/<run_id>/`.

5. **Lane `B2-3c` — `b2_aya_e23.py` (`--model aya`, 1 L4 job):**
   - *Scope:* Deduplicated `E23` reciprocal swapped `SCREEN` image–caption pairs from Phase 3 `E23` pair plan + authentic parity anchors, extracting Aya midpoint `image_caption` `last_caption` and `caption_mean` (`<f4`).
   - *Outputs:* `phase5/track_b/features/b2/aya_e23/<run_id>/`.

6. **Optional Lane `B2-3d` — `b2_aya_encoder.py` (`--model aya`, conditional before Stage B4 `E36`):**
   - *Scope:* Triggered only if Aya `E36` (`T59`) is authorized; extracts L2-normalized `image_only` vision-encoder/projector embeddings on `FIT` (`2,160`) and `SCREEN` (`360`) = **2,520** forwards, publishing disjoint `bank` and `query` releases under `phase5/track_b/features/b2/aya_encoder/<run_id>/`.

### 2.3 Parallel Coding Ownership & Execution Order (Once A1 & B1 Receipts Arrive)

1. **Wave 1 (Foundations, parallel):**
   - Chat A: Stage A2 foundation (`a2_common.py`, `a2_fit_oof.py`, `a2_reduce.py`, `tests/test_phase5_a2_foundation.py`).
   - Chat B: Stage B2 foundation (`b2_adapter.py`, `b2_smoke.py`, `tests/test_phase5_b2_foundation.py`).
2. **Wave 2 (Disjoint worker implementations, full parallel fan-out):**
   - Track A: up to 7 parallel coding/CPU execution lanes (`a2_dir2_stratify`, `a2_dir2_e33`, `a2_dir4_subspace`, `a2_dir4_e13`, `a2_dir1_calib`, `a2_dir5_concordance`, `a2_dir5_consistency`).
   - Track B: up to 5 parallel worker lanes (`b2_e35_gpu`, `b2_e38_gpu`, `b2_aya_midpoint`, `b2_aya_e31`, `b2_aya_e23`, plus optional `b2_aya_encoder`).
3. **Runtime scheduling:** Run all 15 Track A CPU jobs concurrently as soon as `P5_TRACK_A_PLAN` arrives; run up to 8 concurrent L4 GPU jobs in Stage B2 as soon as `P5_TRACK_B_PLAN` arrives (prioritizing `B2-3a` first if L4 slots are limited so Stage A3 never waits).

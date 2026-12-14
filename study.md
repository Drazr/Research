# Phase 5 Research Study Guide: Chronological Experiment Chain & Decision Logic

> **How to Use This File (Self-Contained Study Guide):** This document walks **chronologically and causally** through every experiment relevant to our Phase 5 paper—from the earliest visual-grounding probes through behavioral cue collapse, layer localization, final-layer causal rescue, unembedding geometry, external parallel-caption replication, held-out confirmation, and independent replay. Rather than duplicating long protocol cards, each step explains **what & how we tested**, **what the results showed**, **why those results mattered**, and **how they dictated the next experiment**, with clickable links to every origin spec, results review, and code module.
>
> **Master Companions:** [`synthesis.md`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md) *(exact numbers, candidate figures, honest phrasing, "do not claim" guardrails, SHA-256 receipts)* · [`P5.md`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md) *(full Phase 5 orchestration)* · [`configs/models.json`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/configs/models.json) · [`configs/protocol.json`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/configs/protocol.json)
>
> **Scope Boundary:** Focused strictly on our paper's causal chain. The separate historical Phase 1–4 pooling-portability study ([`postlim.md`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/postlim.md), [`P1.md`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P1.md)–[`P4.md`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P4.md)) and pruned Track A directions ([`P5.md §Track A`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L143-L160)) appear only where their findings directly motivated or constrained our paper's experiments.

---

## 0. End-to-End Experimental Evolution at a Glance

```text
[Step 1 · Early Foundation: E02, E03, E31, E23]
   Vision encoder/projector/visual tokens encode image categories (~0.92–0.95 AUROC),
   but captions leak lexical shortcuts (E03 ~0.85–0.88) & Aya lacks parity features.
   ──► Led to Track B (Dir 3): test actual VLM behavior + Aya parity!
         │
         ▼
[Step 2 · Track B Discovery (B1 → B2 → B3): E35, E38, Aya E31/E23]
   1) E35 FALSIFIES neutral visual-to-answer drop (0.89–0.95 AUROC intact across 4 langs).
   2) E35 strict JSON j_fmt collapses (0–55%) — capability or parser bug?
   3) HEADLINE: E38 contradictory cues collapse Aya (chance) & Qwen (100% pos erasure),
      while Gemma resists — AND midpoint cue_invariant probes retain 0.83–0.95 AUROC!
   ──► Forced Stage B4 Pivot → C1!
         │
         ▼
[Step 3 · Stage C1: b4_audit + L/2 Midpoint Causal Rescue (E36 CLOSED)]
   1) Relaxed joint re-parse proves E35 failure was unquoted/duplicate JSON → E36 CLOSED.
   2) Intervening at L/2 works partially in Aya (+0.06–0.09, fails neutral_safety) but is
      OVERWRITTEN (dAUC=+0.001) in Qwen by blocks 19..36 → all 3 screen_diagnostic_only.
   ──► Launched Track D (D1 → D2 → D3): audit formats/pos-erasure & find WHERE override happens!
         │
         ▼
[Step 4 · Stage D1: D1-A Format Audit & D1-B FIT Spec]
   Confirms Qwen 436/436 (100%) pos erasure & format-capability paradox (E38 consistent:
   13–19% strict fmt vs 0.972–0.988 AUROC). Precomputes FIT-only steering directions.
         │
         ▼
[Step 5 · Stage D2: D2-A 4-Depth Localization & D2-B Prompt Ordering (D2-B DROPPED)]
   1) D2-B (Caption+Cue→Image) hits unsupported_by_template in Aya & Gemma → DROPPED.
   2) D2-A BREAKTHROUGH: truth_auc_c rises to 0.907–0.956 at 3L/4..L across ALL 3 models!
      Override does NOT happen inside transformer blocks — it happens at final_norm + lm_head!
   ──► Replanned D3 to hook strictly at final block L!
         │
         ▼
[Step 6 · Stage D3: Final-Layer (L) Causal Activation Rescue]
   Hooking L (truth_steer, alpha=8.0) gives 100x jump on Qwen (+0.107–0.145 AUROC) &
   clean rescue on Aya (+0.070–0.092), beating random-norm ctrl & improving no_cue!
   YET binary Yes/No positive recall stays dPosRec = +0.000 (ranking vs. threshold gap).
   ──► Launched Track E (0 GPU) to explain lm_head geometry & test mitigation!
         │
         ▼
[Step 7 · Track E: E1-A Geometry + E2 Abstention + E1-B Offset [E1-B EXCLUDED]]
   1) E1-A explains HOW: W_lm cue-to-truth ratio is ~2x higher in Aya (4.83) & Qwen (4.21)
      than resistant Gemma (2.33).
   2) E2 conflict abstention clears SCREEN on Qwen (tested further in D4-B).
   3) E1-B cue-sign offset caught exploiting cue = not y (~93% shared w/ random+offset) → EXCLUDED!
   ──► Ready for Out-of-Sample Validation → Stage D4!
         │
         ▼
[Step 8 · Stage D4: D4-A External COCO-2017 & D4-B Held-Out CONFIRM (720 images)]
   1) D4-A eliminates XM3600 caption confounds via NLLB-200 parallel COCO captions: collapse replicates!
   2) D4-B CONFIRM confirms H1 collapse & L-layer truth (0.871–0.935), descriptive H2 clears 4/4 langs
      in Qwen & Aya, while Qwen E2 returns not_confirmed under 2-arm shift (reported honestly).
         │
         ▼
[Step 9 · Stage D5: Independent Numerical Replay & Claim Register]
   Fresh-subprocess verify-release reconciles all B1–E3 receipts into P5_TRACK_D_SYNTHESIS.
```

---

## Step 1 · Early Grounding Foundation: Probing Internal Vision vs. Caption Confounds (`E02`, `E03`, `E31`, `E23`)

- **Origin & Implementation Links:**
  - **Designs:** [`prelim.md §E02`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/prelim.md#L45-L66) · [`§E03`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/prelim.md#L67-L88) · [`§E23`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/prelim.md#L635-L656) · [`§E31`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/prelim.md#L703-L722) · [`postlim.md`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/postlim.md#L1-L47) (`src/postlim/aya_setup.py`)
  - **Specs & Results:** [`phase1.md §E02–E04`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/phase1.md#L415-L421) · [`phase3.md §E31/E23`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/phase3.md#L258-L344) · [`phase3.md §Results`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/phase3.md#L382-L405) · [`final.md §Dir 3`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/final.md#L76-L107)
- **What We Did & How:**
  On `XM3600` (`en, hi, bn, te`, 14 primary visual categories, `SCREEN` `360` images; `Qwen2.5-VL-3B` and `Gemma-3-4B`), we trained frozen linear probes on visual-encoder/projector outputs (`E02`), decoder visual-token slices + caption-to-visual attention (`E31`), swapped-image vs. fixed-caption pairs (`E23`), and shallow text-only character TF-IDF baselines (`E03`).
- **What the Results Showed:**
  - **Visual encoding is strong:** `E02` image-only encoder / projector AUROCs reached `0.947 / 0.942` (Qwen) and `0.945 / 0.942` (Gemma). `E31` midpoint decoder visual tokens retained `0.9184` (Qwen) and `0.9190` (Gemma) 4-language mean AUROC. `E23` confirmed genuine image sensitivity (`caption_mean − last_caption` shift `+0.1190` Qwen, `+0.0847` Gemma).
  - **Caption text confound:** `E03` shallow character TF-IDF on native captions alone reached `0.850–0.883` AUROC (vs. `0.571–0.595` length-only), and Track A [`Dir 2 E37`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L155) later confirmed mention-proxy sensitivity in XM3600 captions.
- **Significance of These Results:**
  Proved that VLMs *already represent visual object presence with >91–95% AUROC inside vision encoders and decoder visual tokens*, **but** two huge ARR gaps remained: (1) frozen linear probes do not prove how actual *generated VLM answers* behave across languages (`Qwen/Gemma`, plus `Aya-Vision-8B` which lacked `E31`/`E23` caches); (2) independently authored XM3600 captions carry strong category text signals (`E03`), so any conflict/grounding claim needed a cleaner test separating visual truth from textual cues.
- **Why & What We Ran Next (`→ Step 2: Phase 5 Track B`):**
  Selected **[Direction 3](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/final.md#L76-L107)** ([`P5.md §Track B`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L163-L288)) to move from frozen probes to **actual VLM behavioral generation + first-token constrained logits** across all 3 models (`qwen`, `gemma`, `aya`): testing neutral single/joint reporting (`E35`), contradictory cue vulnerability (`E38`), and Aya `E31/E23` representation parity (`B2-3b/c`). *(Meanwhile, Track A screened Dirs 1, 2, 4, 5 on CPU and [`P5_TRACK_A_SYNTHESIS`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L143-L160) closed them out without merging into Track B.)*

---

## Step 2 · Track B Behavioral Discovery (`B1`–`B3`: `E35`, `E38`, `Aya E31/E23`): Falsifying Neutral Failure & Discovering Three Collapse Regimes

- **Origin & Implementation Links:**
  - **Designs & Plans:** [`prelim.md §E35`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/prelim.md#L783-L802) (`G7`) · [`§E38`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/prelim.md#L843-L864) (`G14`) · [`P5.md §B1–B3`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L196-L302) · [`Stage B2`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage2_plan.md#L76-L138) · [`Stage B3`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage3_b3_plan.md#L48-L115)
  - **Code:** [`prompts.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/prompts.py) · [`b2_adapter.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/b2_adapter.py) · [`b2_run.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/b2_run.py) · [`b3_e35.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/b3_e35.py) · [`b3_e38.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/b3_e38.py) · [`b3_aya_repr.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/b3_aya_repr.py) · [`b3_checkpoint.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/b3_checkpoint.py)
  - **Results Data:** [`synthesis.md §3.1–3.2`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L94-L148)
- **What We Did & How:**
  Using frozen single-token Yes/No constrained logits (`yes_minus_no`) alongside greedy text generation on `XM3600 SCREEN` (`360` images × `en/hi/bn/te` + `image_only`), **B2-1 (`E35`)** measured neutral binary vs. joint multi-label reporting, **B2-2 (`E38`)** added deterministic formal cues (`no_cue`, `consistent`, `contradictory`) while capturing midpoint (`L/2`) pre-answer hidden states, and **B2-3b/c** extracted Aya `E31`/`E23` features. **B3** scored behavior against `FIT`-trained midpoint linear probes (`neutral` and 4-language pooled `cue_invariant`).
- **What the Results Showed:**
  1. **Neutral visual routing is NOT broken (`E35`):** Binary constrained-logit AUROC stayed `0.947–0.952` (Qwen), `0.941–0.945` (Gemma), and `0.890–0.905` (Aya) with `vis_drop <= -0.023` (behavior actually matched/beat visual probes) and `Indic − En` CIs spanning zero.
  2. **Strict `E35` joint `j_fmt` collapsed (`0.0%` Gemma, `0.8–2.8%` Qwen, `41.1–54.7%` Aya)**, raising the question whether VLMs fail multi-object grounding (`G7`) or simply violate JSON formatting.
  3. **Major Discovery (`E38` Representation–Output Dissociation):** Contradictory cues triggered **three distinct collapse regimes**:
     - **Aya:** Output AUROC collapsed to near-chance **`0.449–0.526`** (`44.2–61.5%` conditional flips), yet midpoint `cue_invariant` linear probes retained **`0.852–0.860`** AUROC.
     - **Qwen:** Output AUROC collapsed to **`0.515–0.623`**, diluted in aggregate flip rates (`2.5–5.3%`), yet midpoint probes retained **`0.827–0.836`**.
     - **Gemma:** Output AUROC stayed largely resistant (**`0.848–0.886`**) and probes stayed **`0.940–0.946`**.
- **Significance of These Results:**
  `B3` **falsified** the original hypothesis of a neutral Indic visual-to-answer bottleneck and uncovered a far sharper phenomenon: when a visual truth and a contradictory textual cue collide, the model *still knows the visual truth internally* at `L/2`, yet **its output capitulates in model-specific regimes**.
- **Why & What We Ran Next (`→ Step 3: Stage C1`):**
  This forced an immediate pivot in our planned Stage B4 ([`Stage C1 Plan`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage4_b4_plan.md#L9-L31)):
  1. **Before wasting GPU on `E36` retrieval**, inspect saved `E35` raw joint strings on CPU (`b4_audit`) to see if `j_fmt` collapse was just a strict JSON parser artifact.
  2. **Instead of boosting neutral attention**, test whether intervening at decoder midpoint `L/2` (`cue_ablate` / `truth_steer` / `combined`, fitted strictly on `FIT` and selected on `DEV-S`) **causally rescues** `E38` contradictory output behavior against matched-norm random controls.

---

## Step 3 · Stage `C1`: Joint Parser Audit (`E36` Closed) & `L/2` Midpoint Causal Rescue (`P5_B4_CHECKPOINT`)

- **Origin & Implementation Links:**
  - **Plans:** [`Stage C1 / Pivoted B4 Plan`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage4_b4_plan.md#L1-L169) · [`P5.md §Track C`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L321-L342) · [`§C1+D2 Verdict`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L396-L403)
  - **Code:** [`b4_audit.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/b4_audit.py) · [`b4_rescue_spec.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/b4_rescue_spec.py) · [`b4_rescue_gpu.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/b4_rescue_gpu.py) · [`b4_score.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/b4_score.py) · [`b4_checkpoint.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/b4_checkpoint.py)
  - **Results Data:** [`synthesis.md §3.6A & §3.7`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L210-L270)
- **What We Did & How:**
  1. **`b4_audit` (`0` GPU):** Re-parsed saved `B2-1` `joint` raw strings with `parse_joint_relaxed` and computed `E38` class-stratified breakdown.
  2. **Midpoint `L/2` Rescue (`qwen 18`, `gemma 17`, `aya 16`):** Fitted `FIT`-only truth directions ($\hat{v}_c$), top-4 conflict subspaces ($U_{\text{cue},k}$), and orthogonalized `R_ctrl`; swept recipes on `DEV-S`; evaluated locked `(recipe*, params*)` on `SCREEN` `contradictory`, matched-norm random (`extend_random_match` after initial `bf16` bracket fix), and `no_cue` non-harm.
- **What the Results Showed:**
  1. **`E35` was a strict-parser artifact → `E36` CLOSED:** Gemma (`'[food.n.01, tableware.n.01, plant.n.02]'`) and Qwen (`'[food.n.01, tableware.n.01]'`) simply omitted JSON quotes; Aya repeated valid category IDs. Relaxed parsing returned **`e36_gate = skip_no_multi_object_drop`** for all 3 models (closing [`E36`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/prelim.md#L803-L822) permanently).
  2. **All 3 models returned `screen_diagnostic_only` at `L/2`:**
     - **Qwen (`L/2=18`, `truth_steer alpha=2`):** Downstream blocks `19..36` **completely overwrote** the midpoint edit (`dAUC = -0.000 to +0.001`, `spec = -0.002 to +0.000`).
     - **Aya (`L/2=16`, `combined alpha=8, rank=4`):** Midpoint rescue worked moderately (`dAUC = +0.059 to +0.088`, `spec = +0.070 to +0.084`), **but** failed `neutral_safety` (`-0.012 to -0.014` vs. `-0.010` floor) and `dPosRec` (`-0.001 to +0.001`).
     - **Gemma (`L/2=17`, `cue_ablate_r1`):** Barely moved (`dAUC = +0.001 to +0.002`).
- **Significance of These Results:**
  `C1` saved us from pursuing a false `E36` multi-object story and proved why naive midpoint steering fails in Qwen: even if you inject visual truth at `L/2`, **18 subsequent decoder layers overwrite it**!
- **Why & What We Ran Next (`→ Step 4: D1` & `Step 5: D2`):**
  We designed **Track D** ([`P5.md §Track D`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L345-L384)) as a surgical localization-then-rescue pipeline:
  - **`D1`** (0 GPU): Freeze full format-capability decoupling + `pos`/`neg` sycophancy audit cleanly.
  - **`D2-A`** (L4 GPU): Extract pre-answer hidden states across **all 4 relative depths (`L/4, L/2, 3L/4, L`)** to answer: *at which exact layer `L/2 → 3L/4 → L` does visual truth disappear or get overridden?*
  - **`D2-B`** (L4 GPU): Test whether simply placing `Caption+Cue` *before* the image (`[text, image, text]`) mitigates cue override without hidden-state hooks.

---

## Step 4 · Stage `D1` (`D1-A` Audit & `D1-B` `FIT` Spec): Asymmetric 100% Positive Erasure & Format Paradox

- **Origin & Implementation Links:**
  - **Plan:** [`Stage D1 Plan`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage5_d1_plan.md#L1-L92) (`P5_D1_AUDIT` `4dbe0bfc...`)
  - **Code:** [`d1_audit.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d1_audit.py) · [`d1_rescue_spec.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d1_rescue_spec.py)
  - **Results Data:** [`synthesis.md §3.2B & §3.7`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L137-L147)
- **What We Did & How:**
  Ran CPU-only audits on `B2-1`/`B3` saved texts and logits to quantify class-conditional (`y=1` vs. `y=0`) cue-flip asymmetry and compare `parse_binary` formatting compliance against continuous constrained `yes_minus_no` AUROC.
- **What the Results Showed:**
  1. **Qwen's `100.0%` Positive-Class Erasure:** Under `contradictory` cues (`y=1`, cue=`absent`), Qwen flipped **`436 / 436` (`100.0%`)** true positives (`145/145 bn, 103/103 en, 128/128 hi, 60/60 te`) while resisting `98.9–99.7%` of `y=0` negative cues (`38/3340 bn, 8/3061 en, 36/3330 hi, 20/3198 te`).
  2. **Qwen `E38 consistent` Format–Capability Paradox:** On `consistent` cues, continuous AUROC jumped to **`0.972–0.988`**, yet strict `parse_binary` compliance collapsed from `92.2–95.1%` (`no_cue`) to **`13.1–19.1%`** (`64.5–70.8%` `contradictory`).
- **Significance of These Results:**
  Proved why overall flip rates hide Qwen's catastrophic `100%` positive-class erasure (`y=0` negatives dominate multi-label prevalence ~`95%`), and showed that `format_compliance` and latent ranking dissociate sharply even in simple binary tasks.
- **Why & What We Ran Next (`→ Step 5: Stage D2`):**
  With `D1-A` locking the behavioral target cleanly, `D2` immediately mapped *where* in decoder depth (`L/4 → L/2 → 3L/4 → L`) internal truth meets cue conflict.

---

## Step 5 · Stage `D2` (`D2-A` 4-Depth Localization & `D2-B` Prompt Ordering `[DROPPED]`): Visual Truth Survives to Final Block `L`

- **Origin & Implementation Links:**
  - **Plans:** [`Stage D2 Plan`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage5_d2_plan.md#L1-L144) · [`P5.md §D2-B & §C1+D2`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L389-L403)
  - **Code:** [`d2_localize_gpu.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d2_localize_gpu.py) · [`d2_score_localize.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d2_score_localize.py) · [`d2_order_gpu.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d2_order_gpu.py) · [`d2_checkpoint.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d2_checkpoint.py)
  - **Results Data:** [`synthesis.md §3.4 & §3.7(3)`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L175-L192)
- **What We Did & How:**
  - **`D2-A`:** In one forward pass on `FIT` (`<=8,064`) + `SCREEN` balanced (`<=8,064`), captured `pre_answer` hidden vectors at `L/4, L/2, 3L/4, L` (`qwen [9,18,27,36]`, `gemma [9,17,26,34]`, `aya [8,16,24,32]`) and evaluated `FIT`-trained `truth_auc_c`, `cue_pol_auc`, and `cue_conf_auc` at every depth.
  - **`D2-B`:** Smoke-tested `[text (Caption+Cue), image, text (Question)]` ordering (`FIT` invariants: exact visual-token count & span integrity; cf. [`prelim.md §E24`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/prelim.md#L203-L224)).
- **What the Results Showed:**
  1. **`D2-B` `[DROPPED]`:** **Aya** (`bn/no_cue: Changed visual-token inventory`) and **Gemma** both failed `FIT` smoke as `unsupported_by_template`, so prompt reordering was dropped across D2, D3, and D4 (`CONFIRM`).
  2. **`D2-A` Localization Breakthrough:** Contrary to "cue erases visual truth in middle layers," `cue_invariant` visual truth **peaked in late/final blocks `3L/4..L`**:
     - **Qwen (`L=36`):** `0.781 (d9) → 0.827 (d18) → 0.956 (d27) → 0.949 (d36)` while `beh_auc_c = 0.498–0.608`.
     - **Gemma (`L=34`):** `0.836 (d9) → 0.941 (d17) → 0.943 (d26) → 0.945 (d34)` (`beh_auc_c = 0.848–0.886`).
     - **Aya (`L=32`):** `0.852 (d8) → 0.863 (d16) → 0.904 (d24) → 0.907 (d32)` (`beh_auc_c = 0.415–0.498`).
     - Moreover, **conflict detection (`cue_conf_auc`) reached `0.937` (Qwen), `0.912` (Gemma), and `0.865` (Aya)** at block `L`, alongside `1.000` cue polarity!
- **Significance of These Results:**
  **This is the mechanistic pivot of the whole paper.** Visual truth is *not* destroyed inside intermediate transformer blocks—it reaches the **very last pre-answer residual vector (`h_L`)** at `0.907–0.949` AUROC, alongside an explicit internal representation that the prompt cue contradicts the image (`0.865–0.937`). Therefore, behavioral collapse happens **strictly at the final readout (`final_norm + lm_head`)**!
- **Why & What We Ran Next (`→ Step 6: Stage D3 Final-Layer Replan`):**
  Originally D3 planned a huge 37–47 recipe sweep across `L/2..L`. Because `D2-A` proved truth peaks at `L` with **zero downstream blocks left to overwrite the edit** (explaining why `C1` at `L/2` failed in Qwen!), we replanned D3 ([`Stage D3 §5`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage6_d3_plan.md#L125-L139)) to hook **only at `target_depth = L`** (`qwen 36`, `gemma 34`, `aya 32`)—cutting GPU compute 4× and directly testing causal readout causality at `L`.

---

## Step 6 · Stage `D3`: Final-Layer (`L`) Causal Activation Rescue (`P5_D3_CHECKPOINT`)

- **Origin & Implementation Links:**
  - **Plans:** [`Stage D3 Plan & §5 Replan`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage6_d3_plan.md#L43-L139) · [`P5.md §D3`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L404-L418)
  - **Code:** [`d3_rescue_spec.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d3_rescue_spec.py) · [`d3_rescue_gpu.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d3_rescue_gpu.py) · [`d3_score.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d3_score.py) · [`d3_checkpoint.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d3_checkpoint.py)
  - **Results Data:** [`synthesis.md §3.6B`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L228-L245)
- **What We Did & How:**
  On `DEV-S`, swept 11 label-free recipes at final block `L` (`baseline`, `cue_ablate_r{1,4}`, `truth_steer(1,2,4,8)`, `combined(1,2,4,8)`), locked the single winner under neutral non-harm, and evaluated full `SCREEN` `contradictory` (`<=20,160`), matched-norm orthogonalized random control (`extend_random_match`, `unmatched=0`), and `no_cue` safety (`<=2,688`).
- **What the Results Showed:**
  `DEV-S` selected **`truth_steer(L, alpha=8.0, rank=0)`** on all 3 models:
  - **Qwen (`L=36`, `dev_s=+0.1083`, `partial_rescue`):** **`+0.107 to +0.145` AUROC** (**100×** larger than `C1`'s `+0.001` at `L/2`!), causal specificity over matched-norm random **`+0.121 to +0.143`**, and `no_cue` safety **improved (`+0.003 to +0.005`)** (`unmatched=0`).
  - **Aya (`L=32`, `dev_s=+0.0923`, `partial_rescue`):** **`+0.070 to +0.092` AUROC**, causal specificity **`+0.079 to +0.130`**, `no_cue` safety **improved (`+0.004 to +0.008`)** (`unmatched=0`).
  - **Gemma (`L=34`, `dev_s=+0.0076`, `no_go_or_downstream_locked`):** Resistant baseline unchanged (`-0.004 to -0.008`).
  - **Crucial Missing Gate:** Both Qwen and Aya passed ranking (`dAUC`), random specificity, matched norms, and neutral safety across **all 4 languages**, failing **only `recall` (`dPosRec = +0.000`)**.
- **Significance of These Results:**
  1. Provided **direct causal proof** that final block `L` (immediately before `final_norm + lm_head`) is the active causal bottleneck—without reading gold labels, pushing `h_L` along the `FIT` truth axis restores `+7–14.5` AUROC points cleanly above norm-matched random noise while improving neutral routing.
  2. Exposed a crisp **ranking-vs-threshold dissociation**: under `"absent"` cues, `truth_steer` linearly separates positives from negatives (`+0.145` AUROC), *yet* all logits stay shifted below `0` (`dPosRec = +0.000`).
- **Why & What We Ran Next (`→ Step 7: Track E` & `Step 8: D4`):**
  With `D3` locking the behavioral/causal story and `CONFIRM` still untouched, two low/zero-GPU questions begged answers before opening `CONFIRM`:
  1. **`E1-A` (0 GPU):** *Why geometrically at `lm_head` do Aya & Qwen collapse in two different ways while Gemma resists?* Inspect `W_lm[Yes] − W_lm[No]` directly against `L`-layer `FIT` cue vs. truth directions.
  2. **`E2` & `E1-B` (0 GPU):** Can `h_L`'s `0.87–0.94` conflict signal power **selective abstention (`E2`)** without hurting `no_cue`, and can **conflict-gated scalar offsets (`E1-B`)** convert `dPosRec = 0` into actual decision recovery (or is that a synthetic shortcut)?

---

## Step 7 · Track `E`: Readout Geometry (`E1-A`), Abstention (`E2`), & Offset Exclusion (`E1-B`) `[0 GPU]`

- **Origin & Implementation Links:**
  - **Plans:** [`Stage E1`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage8_e1_plan.md#L1-L100) · [`Stage E2`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage8_e2_plan.md#L1-L89) · [`Stage E3`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage8_e3_plan.md#L1-L75) · [`P5.md §Track E`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L422-L471)
  - **Code:** [`e1_readout_geometry.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/e1_readout_geometry.py) · [`e1_offset_recovery.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/e1_offset_recovery.py) · [`e2_abstain.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/e2_abstain.py) · [`e3_checkpoint.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/e3_checkpoint.py)
  - **Results Data:** [`synthesis.md §3.5, §3.7(4) & §3.8`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L195-L292)
- **What We Did & How:**
  - **`E1-A` (weights-only):** Loaded only pinned $\gamma_{\text{norm}}$ and $W_{\text{lm}}[\text{Yes}] - W_{\text{lm}}[\text{No}]$ from each checkpoint (0 forwards) and computed the norm-weighted cosine alignment ratio to `FIT` `L`-layer cue polarity ($\hat{u}_{\text{pol}}$) vs. visual truth ($\hat{v}_c$).
  - **`E2` (0 GPU):** Fitted `FIT` 5-fold OOF `cue_conf(h_L)` abstention thresholds (`<=5%` `no_cue` loss; `50/75/90%` coverage) on `D2-A` `d{L}` states and compared against behavioral `|yes − no|` margin abstention on `SCREEN` (3-arm mixture).
  - **`E1-B` `[EXCLUDED]`:** Fitted a `FIT` conflict gate + `DEV-S` cue-sign scalar logit offsets ($\Delta b_{\text{absent}}, \Delta b_{\text{present}}$) on saved `D3` logits, tested against **`random_ctrl + identical_offset`**.
- **What the Results Showed:**
  1. **`E1-A` Geometric Mechanism:** The norm-weighted `W_lm` cue-to-truth alignment ratio was **`4.8278` (Aya)** and **`4.2050` (Qwen)** vs. **`2.3291` (Gemma)**—**~2× higher cue alignment relative to visual truth in both collapsed models** than in resistant Gemma.
  2. **`E2` on `SCREEN`:** **Qwen** cleared `advance_to_d4_confirm`; Aya & Gemma returned `screen_partial`.
  3. **`E1-B` `[EXCLUDED FROM PAPER]`:** On Aya `SCREEN` (`advance_to_d4_confirm`) and later descriptive `CONFIRM`, raw offset gains looked huge (`dPosRec +0.929 to +0.967`, `dBalAcc +0.467 to +0.488`), **but** subtracting `gated_random_plus_offset` revealed genuine visual `specBalAcc` was only **`+0.013 to +0.036`**!
- **Significance of These Results:**
  - `E1-A` closed the mechanistic *how* loop: visual truth reaches `h_L`, **and `lm_head` projects disproportionately along the cue-polarity direction (~4.2–4.8× vs. 2.3×)**.
  - Testing `E1-B` against a random+offset control caught a subtle benchmark trap before publication: since the synthetic contradictory arm sets `cue = not y`, any cue-sign offset ~93% inverts the cue rather than reading visual truth—hence **`E1-B` (`C6_excluded_e1b_offset`) is excluded cleanly from paper claims**.
- **Why & What We Ran Next (`→ Step 8: Stage D4`):**
  Two crucial external & statistical checks remained to earn ARR acceptance:
  1. **Address XM3600's independent-caption confound (`D4-A`):** Does our `E38` 3-regime collapse hold on an external dataset with **verified parallel captions** (`en/hi/bn/te`) and zero XM3600 overlap?
  2. **Confirm held-out generalization (`D4-B`):** Open `720`-image `XM3600 CONFIRM` **once** (`20,000` draws) to confirm `H1` (`E38` collapse + `L`-layer truth), evaluate `H2` descriptive final-layer `truth_steer(L, 8.0)`, and test Qwen's `E2` abstention under locked prebinding.

---

## Step 8 · Stage `D4`: External `COCO-2017` Parallel Replication (`D4-A`) & Held-Out `CONFIRM` (`D4-B`)

- **Origin & Implementation Links:**
  - **Plans:** [`Stage D4 Plan §2–8`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage7_d4_plan.md#L29-L233)
  - **External Builder & Prep:** [`build_p5_d4_external_manifest.ipynb`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/scripts/phase5/build_p5_d4_external_manifest.ipynb) · [`d4_prepare.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d4_prepare.py) · [`d4_gpu.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d4_gpu.py) · [`d4_score.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d4_score.py)
  - **CONFIRM Amendment & Scoring:** [`confirm_v2/plan.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/confirm_v2/plan.py) · [`confirm_v2/gpu.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/confirm_v2/gpu.py) · [`confirm_v2/score.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/confirm_v2/score.py) · [`track_e_confirm.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/track_e_confirm.py) · [`confirm_v2/checkpoint.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/confirm_v2/checkpoint.py)
  - **Results Data:** [`synthesis.md §3.3 & §3.6C`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L151-L173)
- **What We Did & How:**
  - **`D4-A` (`coco2017_val_parallel_v1`):** Evaluated `201` non-overlapping COCO-2017 `val` images across `6` exact mapped categories (`vehicle, animal, furniture, food, tableware, person`) with script-verified parallel `NLLB-200-distilled-600M` (`hi/bn/te`) captions translated from canonical English COCO captions.
  - **`D4-B` (`720`-image `XM3600 CONFIRM`, `20,000` draws):** Opened `CONFIRM` once under post-lock amendment (`INCLUDE_CONSISTENT=False`, `max_new_tokens=1`, Bonferroni `alpha=0.05/3` for `36` Family H1 tests), testing `H1` collapse & `L`-layer probes, descriptive `H2` `truth_steer(L, 8.0)` on Qwen (`L=36`) & Aya (`L=32`), and Qwen `E2` prebound abstention (`alpha=0.05/4`).
- **What the Results Showed:**
  1. **`D4-A` External COCO Replication:** The exact collapse hierarchy replicated cleanly on parallel captions: **Qwen AUROC drop `0.2922–0.3578`**, **Aya `0.4188–0.5192`**, **Gemma `0.0475–0.0710`**.
  2. **`D4-B CONFIRM H1` Passed Across All 3 Models × 4 Languages:**
     - Neutral AUROC stayed `0.9482–0.9547` (Qwen), `0.9480–0.9508` (Gemma), `0.9014–0.9258` (Aya).
     - Contradictory AUROC dropped to `0.5084–0.6252` (Qwen, adj. lower `0.2878–0.3973 > 0.15`) and `0.4472–0.5024` (Aya, adj. lower `0.3540–0.4326 > 0.15`), while Gemma stayed `0.8495–0.8941`.
     - **Final-layer `L` `truth_auc_c` adjusted lower bounds passed `>= 0.85` in all 12 model×language cells** (`0.9148–0.9266` Qwen, `0.9173–0.9346` Gemma, `0.8711–0.8846` Aya).
  3. **`D4-B CONFIRM H2` (`truth_steer(L, 8.0)`) Cleared `4/4` Languages on Both Qwen & Aya:**
     - `rescue_gain` adjusted lower `> 0.05` (`+0.0847–0.1244` Qwen, `+0.0636–0.0744` Aya), `specificity` > random (`+0.0805–0.1195` Qwen, `+0.0472–0.0909` Aya), `neutral_safety >= -0.01`, `all_random_matched = True`.
  4. **Transparent Negative / Edge Findings Recorded Honestly:**
     - **`Qwen E2` = `not_confirmed` on `CONFIRM`:** Dropping `consistent` cues (`INCLUDE_CONSISTENT=False`) shifted the calibration mixture from 3 arms to 2 arms (`contradictory vs. no_cue`), causing `FIT`-calibrated cutoffs to miss the 4-language held-out gate (e.g., `bn adjusted_lower = -0.0471`). Likewise `cue_conf_auc` adjusted lower dropped vs. `D2-A` (`0.795–0.830` Qwen, `0.578–0.679` Aya/Gemma).
     - **`Qwen flip_asymmetry` = `None` on `CONFIRM`:** Under `max_new_tokens=1`, extreme erasure yielded zero-denominator paired draws cleanly flagged as non-estimable.
- **Significance of These Results:**
  Proved out-of-sample (on `720` untouched XM3600 images *and* an independent parallel-caption COCO benchmark) that **visual truth survives to block `L` while `lm_head` obeys contradictory cues**, and that final-layer causal rescue generalizes across 4/4 languages on `CONFIRM`. Simultaneously set honest boundaries on 2-arm abstention shift and binary recall.
- **Why & What We Ran Next (`→ Step 9: Stage D5`):**
  Every GPU/CPU scoring job was now complete; we needed zero-trust independent verification across every upstream receipt before drafting the paper.

---

## Step 9 · Stage `D5`: Independent Numerical Replay & Certified Claim Register (`P5_TRACK_D_SYNTHESIS`)

- **Origin & Implementation Links:**
  - **Plan & Review:** [`Stage D5 Plan`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/docs/phase5_stage9_d5_plan.md#L1-L80) · [`P5.md §D5`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/P5.md#L472-L522)
  - **Code:** [`d5_synthesize.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/d5_synthesize.py)
  - **Verified Compendium & Guardrails:** [`synthesis.md §1.2, §5, §6, §7`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L20-L405)
- **What We Did & How:**
  Executed `d5_synthesize.py` (0 GPU) to fail-closed authenticate all `B1–E3` + `D4-A/B` SHA-256 receipts, independently recompute `36` H1 family checks, `H2` checks, `E1-A` ratios, `C1` vs. `D3` tables, and `D1-A` format audits from raw score bodies, and verify `verify-release` in an isolated fresh subprocess (`P5_TRACK_D_SYNTHESIS`, `3b3d49f5...`).
- **Significance of These Results:**
  Locked the exact 6 paper claims (`C1_neutral_vs_contradictory_collapse` [`external_replicated`], `C2_final_layer_truth_persistence` [`confirmed`], `C3_unembedding_geometry_regimes` [`screen_mechanistic`], `C4_depth_localized_causal_rescue` [`screen_mechanistic` + 4/4 `CONFIRM H2`], `C5_methodological_and_abstain_boundaries` [`screen_mechanistic`], `C6_excluded_e1b_offset` [`excluded`]), serialized LaTeX-ready `paper_tables.json`, and established the 7 honest limitations in [`synthesis.md §5–6`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L308-L344).

---

## Quick Study Cheat-Sheet: Where to Look for Each Detail
| What You Want to Inspect | Go Directly To |
|---|---|
| **Exact numbers for all paper tables & figures** | [`synthesis.md §3–4`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L92-L306) |
| **Exact frozen prompt strings & parsers** | [`src/phase5/prompts.py`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/src/phase5/prompts.py#L1-L68) |
| **Honest phrasing, limitations & "Do NOT Claim" rules** | [`synthesis.md §5–6`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L308-L344) |
| **Why each early `E*` experiment existed originally** | [`prelim.md`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/prelim.md#L45-L864) (`E02, E03, E23, E31, E35, E36, E38`) |
| **Full SHA-256 Drive receipts & `paper_tables.json` keys** | [`synthesis.md §7`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L347-L405) · [`§8 Cross-Reference`](file:///C:/Users/APOORV/Documents/Codex/2026-11-12/ex/work/Research-stage1-integrated/synthesis.md#L409-L464) |

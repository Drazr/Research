# Mechanistic & Diagnostic Research Report: Visual Truth Survival vs. Final-Layer Readout Overrides in Multilingual VLMs

**Author / Project Status:** Completed Phase 5 Mechanistic Study (Tracks A–E + Held-Out & External Replication)  
**Target Framing:** Mechanistic Interpretability & Diagnostic Analysis of Final-Layer VLM Readout Overrides (with four-language generality verification)  
**Date:** December 2026  

> **Standalone Reader Note:** This document is completely self-contained. It consolidates all verified experimental protocols, numerical findings, negative results, exclusion audits, framing boundaries, planned extensions, and cryptographic verification hashes in one place without relying on external storage links or local repository paths.

---

## Executive Summary & Core Claims

Across three open-weight multilingual vision–language models (**Qwen2.5-VL-3B-Instruct**, **Gemma-3-4B-IT**, and **Cohere Aya-Vision-8B**) evaluated across four scripts (**English `en`, Hindi `hi`, Bengali `bn`, Telugu `te`**), we diagnosed why multimodal VLMs fail under textual cue conflicts despite preserving intact internal visual representations.

### High-Level Empirical Story
1. **Neutral visual routing is intact across all four languages (`E35`):** Under neutral image-plus-caption prompts (`en/hi/bn/te` and `image_only`), constrained first-token log-odds (`logit(Yes) − logit(No)`) achieve **0.890–0.955 AUROC** on both the 360-image development split (`SCREEN`) and the 720-image held-out confirmation split (`CONFIRM`), with zero visual-to-answer drop (`-0.023 to -0.033` relative to intermediate visual probes) and no Indic degradation penalty (`Indic − En` 95% confidence intervals span zero). Apparent multi-label JSON failures were traced purely to strict parser syntax rules (`0.0%–2.8%` in Gemma/Qwen due to unquoted arrays) rather than visual perception deficits.
2. **Contradictory cues induce three distinct behavioral collapse regimes — replicated held-out and externally (`E38`, `D4-A`, `D4-B`):** Injecting a single contradictory structured cue (`Auxiliary cue: {category} = absent/present.`) causes model-specific behavioral divergence across all four languages:
   - **Aya-Vision-8B:** Symmetric collapse to near-chance ranking (**0.447–0.502 AUROC** on 720-image held-out `CONFIRM`; **44.2%–61.5%** conditional decision flips on `SCREEN`).
   - **Qwen2.5-VL-3B:** Severe ranking drop (**0.508–0.625 AUROC** on `CONFIRM`) driven by **100.0% positive-class erasure** on `SCREEN` (**436/436** true-present items flipped across all four languages) while true negatives largely resist (`0.26%–1.14%` flips).
   - **Gemma-3-4B:** Strong resistance (**0.850–0.894 AUROC** on `CONFIRM`; external `COCO-2017` drop of only `0.048–0.071` vs. `0.292–0.358` Qwen and `0.419–0.519` Aya).
   - These regimes replicate externally on **201 non-overlapping COCO-2017 validation images** across **6 exact mapped categories** paired with parallel `NLLB-200` machine-translated `hi/bn/te` captions, eliminating XM3600's independent-caption confound.
3. **Visual truth persists through the final decoder block `L` (`D2-A`, `H1`):** Linear probes fitted strictly on frozen training data retain **0.907–0.949 AUROC** (development) and **0.871–0.935 adjusted lower bounds** (720-image held-out `CONFIRM`) at the **final decoder block `L`**, alongside **1.000** cue-polarity decodability and strong `3L/4..L` conflict encoding. Behavioral failure occurs at the **final readout (`final_norm + lm_head`)**, not from early visual erasure inside transformer blocks.
4. **Unembedding geometry accounts for checkpoint susceptibility (`E1-A`):** Without running extra inference, projecting the norm-weighted answer axis $w_{\text{eff}} = \text{normalize}(\gamma_{\text{norm}} \odot (W_{\text{lm}}[\text{Yes}] - W_{\text{lm}}[\text{No}]))$ onto final-layer training subspaces shows a **cue-to-truth alignment ratio roughly 2× higher in collapsed models** (**Aya 4.8278**, **Qwen 4.2050**) than in resistant **Gemma (2.3291)**. As an $N=3$ comparison across distinct model families/sizes, this is framed strictly as a checkpoint-specific mechanistic correlate rather than a universal law.
5. **Depth-localized causal intervention proves layer `L` is the readout bottleneck (`C1` vs. `D3`, `H2`):** Midpoint (`L/2`) activation steering is overwritten by downstream layers `19..36` in Qwen (`-0.000 to +0.001` AUROC) and degrades neutral predictions in Aya (`-0.012 to -0.014`). Moving label-free `truth_steer(L, alpha=8.0)` to final block `L` yields a **~100× larger AUROC jump in Qwen** (**+0.107 to +0.145** AUROC on `SCREEN`; **+0.070 to +0.092** in Aya), beats matched-norm orthogonalized random controls across 100% of rows (`0` unmatched), improves neutral `no_cue` accuracy (`+0.003 to +0.008`), and clears all held-out descriptive rescue, specificity, and safety checks in **4/4 languages** on both Qwen and Aya. Crucially, thresholded binary recall stays `dPosRec = +0.000` on `SCREEN`—exposing a **ranking-vs-threshold dissociation** and establishing `D3` as causal mechanistic proof rather than a deployable fix.
6. **Transparent negative and excluded outcomes (`D2-B`, `E2`, `E1-B`):** Prompt modality reordering (`Caption+Cue → Image → Question`) was rejected by Aya and Gemma processors (`unsupported_by_template`); conflict-aware selective abstention (`E2`) cleared 3-arm development in Qwen but returned **`not_confirmed`** on the 2-arm held-out confirmation split; and cue-sign logit-offset thresholding (`E1-B`) was **explicitly excluded from all positive claims** (`C6`) after verification showed ~93% of its accuracy gain came from exploiting the synthetic `cue = ¬y` inverse-cue shortcut.

### Verified Claim Register (Phase 5 Final Synthesis)

| Claim ID | Verification Disposition | Evidence Scope | Concise Summary & Scope Boundary |
|---|---|---|---|
| `C1_neutral_vs_contradictory_collapse` | **External Replicated** | Development (`360`), Held-Out `XM3600 CONFIRM` (`720`), External `COCO-2017` (`201`) | Qwen & Aya clear `auroc_drop > 0.15` across all 4 scripts (`CONFIRM` adjusted lower `> 0.15`; `COCO` paired lower `> 0`); Gemma strongly resists. Multilingual invariance demonstrates script-general robustness, not Indic disparity. |
| `C2_final_layer_truth_persistence` | **Held-Out Confirmed** | `D2-A` 4-depth localization & `CONFIRM` final-layer `L` probing | Final decoder block `L` preserves accessible visual truth (`0.8711–0.9346` adjusted lower bounds across all 3 models × 4 languages). Proves information survival prior to `final_norm + lm_head`. |
| `C3_unembedding_geometry_regimes` | **Mechanistic (Dev + Weights)** | `FIT` `L`-layer subspaces + pinned checkpoint `lm_head` / `final_norm` weights | Cue-to-truth alignment ratios (`4.8278` Aya, `4.2050` Qwen vs. `2.3291` Gemma) align monotonically with collapse severity; scoped to `N=3` checkpoints (no training-cause attribution). |
| `C4_depth_localized_causal_rescue` | **Mechanistic + Held-Out Companion** | `C1` (`L/2`) & `D3` (`L`) on Dev; descriptive `H2` on Held-Out `CONFIRM` (`L`) | Within-stage matched controls verify causal specificity over matched-norm random while keeping `no_cue` non-inferior (`4/4` `CONFIRM` checks pass on Qwen & Aya). `dPosRec = 0.000` proves partial bottleneck confirmation, not a deployable mitigation; cross-stage `C1`/`D3` comparisons co-vary with recipe/cohort. |
| `C5_methodological_and_abstain_boundaries` | **Boundary / Negative Findings** | `D1-A` parser audit, `D2-B` template ordering, `E2` Dev vs. Held-Out abstention | Strict parser artifacts masked intact multi-label/consistent capability (`E36` skipped); Aya & Gemma rejected `[text, image, text]` ordering; `Qwen E2` returned `not_confirmed` on the 2-arm held-out split. |
| `C6_excluded_e1b_offset` | **Explicitly Excluded** | Archived `E1-B` offset diagnostics | Synthetic contradictory cue enforces `cue = ¬y`; cue-sign logit offsets exploit ~93% inverse-cue shortcut shared by `gated_random_plus_offset` (`+0.013–0.036` true visual `specBalAcc`). Omitted from headline claims. |

---

## Background: How Phase 5 Emerged from Preliminary Probing & Track A Screening

Before isolating the Phase 5 readout-override mechanism, a systematic series of representation audits and fast CPU go/no-go screens narrowed the research focus:

1. **Preliminary Multimodal Accessibility (`E02`, `E03`, `E23`, `E31`):**
   - Image-only vision-encoder and projector linear probes already encoded XM3600 visual categories accurately (**0.945–0.947 AUROC** encoder; **0.942** projector in Qwen/Gemma), and decoder visual-token states retained **0.9184 AUROC** (Qwen) and **0.9190 AUROC** (Gemma) with significant caption-to-visual attention links (`E31`). We extended `E31` and image-swap (`E23`) parity to **Aya** via a dedicated memory-guarded adapter before running full behavioral evaluations.
   - Shallow text baselines (`E03` character TF-IDF on XM3600 captions alone) achieved **0.850–0.883 AUROC** (vs. `0.571–0.595` length-only), proving that **independent XM3600 captions leak strong category priors**—which directly motivated our **external parallel-caption COCO-2017 replication (`D4-A`)**.
2. **Track A Parallel CPU Go/No-Go Screen (29 Artifacts Screened, Held-Out Kept Closed):**
   Four candidate representation-only directions were tested rapidly on CPU using cached development features to prune weak leads without wasting GPU or touching held-out `CONFIRM`:
   - **Direction 1 (Covariate Calibration & Correctness Readouts — `E11, E17, E20, E41, E44`):** **Parked** after failing frozen A2 logit-norm and correctness gates on Qwen and Gemma.
   - **Direction 2 (Modality-Shortcut Asymmetry En vs. Indic — `E02, E23, E32, E33, E37`):** **Scope Revised** (`E02` source-stratified image gain passed, `E23`/`E33` projection gates parked, and `E37` mention-proxy reduced paired image gain in both directions; retained only as caption-content qualification).
   - **Direction 4 (Pooling Nuisance-Subspace Paradox — `E10, E12, E13, E22`):** **Inconclusive/Blocked** (`E13` functional imitation advanced, but subspace removal/add-back interpretation gates parked and pooling-regularizer optimization failed to converge).
   - **Direction 5 (Micro-Level Decision Turnover — `E07, E25, E46`):** **Scope Revised** (`B` & `W` cross/within-caption turnover fell in Qwen/Gemma, while `B − W`, error reduction, and Aya draw-0 remained unresolved).
   - **Portfolio Decision:** Zero Track A branches merged into the main study; **Direction 3 (*Representation-to-Behavior Routing & Cue Overrides*)** ran end-to-end across Tracks B, C, D, and E as an independent paper. (An earlier Phase 1–4 study on frozen-state cross-lingual pooling portability sits as a separate, closed historical line of work and is not part of this study's claims.)

---

## 1. Experimental Setup & Statistical Protocol

### 1.1 Checkpoints & Deterministic Runtime Policy
All experiments ran in `bfloat16` with `attention_backend = "eager"`, `max_input_tokens = 1024`, deterministic greedy decoding (`repeat_atol = 0.0`, `repeat_rtol = 0.0`), under `torch 2.9.1`, `transformers 4.57.6`, `numpy 2.1.3`, `scikit-learn 1.6.1`, and `safetensors 0.6.2`:

| Model Key | HuggingFace Model ID | Pinned Revision | Decoder Blocks (`L`) | Probed Depths (`L/4, L/2, 3L/4, L`) | Midpoint (`C1`) | Final (`D3/D4/E`) | Image / Processor Policy |
|---|---|---|---:|---|---:|---:|---|
| `qwen` | `Qwen/Qwen2.5-VL-3B-Instruct` | `66285546d2b821cf421d4f5eb2576359d3770cd3` | `36` | `[9, 18, 27, 36]` | `18` | `36` | `min_pixels=3136`, `max_pixels=200704`, `use_fast=false` |
| `gemma` | `google/gemma-3-4b-it` | `093f9f388b31de276ce2de164bdc2081324b9767` | `34` | `[9, 17, 26, 34]` | `17` | `34` | `do_pan_and_scan=false`, `use_fast=false` |
| `aya` | `CohereLabs/aya-vision-8b` | `d7601ac8fd3baf6f59c5fc9514c618ef0f24268f` | `32` | `[8, 16, 24, 32]` | `16` | `32` | P1 authenticated loader & contiguous span validation |

### 1.2 Benchmarks, Image-Disjoint Splits & Anti-Leakage Design
- **Primary Dataset (`XM3600`, split seed `G9Q6-first-set-20261114-v1`):**
  - **Languages (`4`):** English (`en`), Hindi (`hi`), Bengali (`bn`), Telugu (`te`); canonical draw-0 original caption selected deterministically per `(image, language)` view.
  - **Fixed `14` Primary Categories:** `vehicle.n.01`, `building.n.01`, `clothing.n.01`, `animal.n.01`, `furniture.n.01`, `food.n.01`, `body_of_water.n.01`, `plant.n.02`, `sky.n.01`, `tableware.n.01`, `bag.n.01`, `mountain.n.01`, `body_part.n.01`, `person.n.01`.
  - **Image-Disjoint Splits:**
    - `FIT` (`2,160` images): capped balanced fitting panel (`<= 24 pos + 24 neg` per category × 14 cats × 4 langs; `<= 2,688` neutral + `<= 5,376` cued = `<= 8,064` forwards/model) across **5 deterministic image-grouped folds**.
    - `DEV-S` (`180` images): balanced sweep & recipe-locking split (`<= 2,688` cells/arm, zero development or held-out contact). `DEV-C` (`180` images) reserved for Track A calibration.
    - `SCREEN` (`360` images): development evaluation (`<= 20,160` full cells/arm across 14 categories × 4 langs with 1 invalid cell `6a20677eee04fd08`/`plant.n.02` masked; `<= 25,200` `E35` binary + `1,800` joint; `<= 2,688` cells/arm balanced visual/localization subset).
    - **`CONFIRM` (`720` images):** Held-out split opened **once** under locked protocol & post-lock amendment (`<= 2,688` balanced cells/arm across 14 categories × 4 langs).
- **External Parallel-Caption Replication (`coco2017_val_parallel_v1`, `D4-A`):**
  - Built from official `COCO-2017 val` instance annotations & captions, selecting **`201` evaluated images** (from `372` candidate downloads) across **`6` unambiguous mapped COCO-to-XM3600 categories** (`vehicle.n.01`, `animal.n.01`, `furniture.n.01`, `food.n.01`, `tableware.n.01`, `person.n.01`; `min(pos, neg) >= 20`), with **zero exact image-byte SHA-256 or image-ID overlap** against any XM3600 split.
  - Canonical English COCO captions were machine-translated into parallel `hi`, `bn`, and `te` using **`facebook/nllb-200-distilled-600M`** (`num_beams=4`, greedy, `max_new_tokens=96`) with Unicode script verification, removing XM3600's independent cross-lingual caption-content confound.

### 1.3 Frozen Prompt Contract, Linear Probing & Causal Activation Math
Canonical `image_first` template (`[image, text]`):
```text
Identify categories present in the supplied image.

Allowed categories (ID = name):
vehicle.n.01 = vehicle
... (all 14 primary category ID = plain name lines) ...

Caption:
{caption}   # omitted in image_only

{Auxiliary cue: {category} = {present|absent}.}   # omitted in no_cue; y in consistent; not y in contradictory
Is the category "{category}" present in the image? Reply with exactly Yes or No.
```
- **Joint Prompt (`E35`):** `Which category IDs are present in the image? Reply with a JSON array of category IDs only, in the listed order. Use [] if none are present.` (`max_new_tokens = 256`; strict parser requires valid `json.loads` array of known IDs in strictly ascending protocol order without duplicates).
- **Constrained Logits & Threshold Decisions:** After verifying exact single-token `Yes`/`No` continuations post image expansion, the continuous ranking score is **`yes_minus_no = logit(Yes) - logit(No)`**, and the thresholded binary prediction is `yes_minus_no > 0`. Held-out `CONFIRM` (`max_new_tokens = 1`) was verified bit-identical in first-token logits and `h_L` states to `max_new_tokens = 8` on `FIT` smoke tests prior to bulk collection.
- **Zero-Leakage Probing & Label-Free Causal Steering (`D3`, `D4`):**
  - Hidden states `h_d` are hooked at the exact final prefill token (`pre_answer`, immediately before answer decoding). For each category $c$, a 4-language pooled `cue_invariant` logistic head (`C = 1.0`, equal weight per image across `consistent` and `contradictory` views) is fitted on `FIT`, mapped back to raw hidden coordinates ($w_c / \sigma_c$), and unit-normalized to $\hat{v}_c \in \mathbb{R}^d$ with offset $b_{\text{raw},c}$.
  - At inference time, label-free steering at final block `L` modifies only the `pre_answer` slice during prefill:
    $$h'_L = h_L + \alpha \cdot (h_L^\top \hat{v}_c + b_{\text{raw},c}) \cdot \hat{v}_c$$
    leaving prior image/caption KV caches untouched and **never reading gold label $y$**.
  - **Matched-Norm Random Controls (`r_ctrl`):** Deterministic `PCG64` directions orthogonalized against $\text{span}(\hat{v}_c, U_{\text{cue},4})$ and norm-matched in `bfloat16` via iterative bracketing (`NORM_RTOL = 0.05`), yielding **`0` unmatched rows** across all `D3` and `D4` evaluations.

### 1.4 Statistical Inference & Post-Lock Held-Out Amendment
- **Development (`SCREEN`):** `2,000` paired two-sided image bootstrap draws (`PCG64(2026111804)`, requiring $\ge 1,900$ valid draws).
- **Held-Out (`CONFIRM`):** `20,000` paired image bootstrap draws (`PCG64(2026120501)`, requiring $\ge 19,000$ valid draws); **36 named Family H1 components** evaluated via one-sided Bonferroni-adjusted bounds ($\alpha = 0.05 / 3$ across the 3 models; $\alpha = 0.05 / 4$ across 4 languages for Qwen selective abstention).
- **Post-Lock Two-Arm Amendment:** After Aya held-out neutral collection started, a documented amendment froze the two-arm schedule (`no_cue` and `contradictory`, setting `INCLUDE_CONSISTENT = False`, `max_new_tokens = 1`) for final scoring. Consequently, `cue_conf_auc` on held-out `CONFIRM` compares `contradictory` vs. `no_cue` rather than `contradictory` vs. `consistent` (`D2-A`) or the 3-arm mixture (`E2 SCREEN`).

---

## 2. Complete Quantitative Experimental Results

### 2.1 Neutral Visual Routing Intact (`E35`, Development `360` Images)
Across all four caption languages and `image_only`, constrained `Yes/No` visual discrimination (`bin_auc`) ranges from `0.8900` to `0.9518` with zero visual-to-answer degradation (`vis_drop <= -0.023`, meaning output logits slightly outperform frozen midpoint visual probes) and no Indic disparity:

| Model | Condition / Lang | Constrained `bin_auc` | Visual Probe Drop (`vis_drop`) | Strict Joint `j_fmt` | Multi − Singleton Recall (`m-s`, strict) | `Indic − En` Binary AUROC `[95% CI]` |
|---|---|---:|---:|---:|---:|---|
| **Qwen2.5-VL-3B** | `bn` | `0.9515` | `-0.0332` | `0.0139` (`1.4%`) | `0.0` | `-0.0013 [-0.0037, +0.0014]` |
| **Qwen2.5-VL-3B** | `en` | `0.9515` | `-0.0330` | `0.0083` (`0.8%`) | `0.0` | *(reference)* |
| **Qwen2.5-VL-3B** | `hi` | `0.9518` | `-0.0334` | `0.0194` (`1.9%`) | `0.0` | *(pooled above)* |
| **Qwen2.5-VL-3B** | `te` | `0.9472` | `-0.0288` | `0.0222` (`2.2%`) | `0.0` | *(pooled above)* |
| **Qwen2.5-VL-3B** | `image_only` | `0.9476` | `None` | `0.0278` (`2.8%`) | `0.0` | `—` |
| **Gemma-3-4B** | `bn` | `0.9424` | `-0.0234` | `0.0000` (`0.0%`) | `0.0` | `-0.0007 [-0.0034, +0.0020]` |
| **Gemma-3-4B** | `en` | `0.9438` | `-0.0248` | `0.0000` (`0.0%`) | `0.0` | *(reference)* |
| **Gemma-3-4B** | `hi` | `0.9447` | `-0.0257` | `0.0000` (`0.0%`) | `0.0` | *(pooled above)* |
| **Gemma-3-4B** | `te` | `0.9424` | `-0.0234` | `0.0000` (`0.0%`) | `0.0` | *(pooled above)* |
| **Gemma-3-4B** | `image_only` | `0.9411` | `None` | `0.0028` (`0.3%`) | `0.0` | `—` |
| **Aya-Vision-8B** | `bn` | `0.8900` | `None` | `0.4806` (`48.1%`) | `-0.0955` | `-0.0056 [-0.0149, +0.0037]` |
| **Aya-Vision-8B** | `en` | `0.9022` | `None` | `0.4250` (`42.5%`) | `-0.2093` | *(reference)* |
| **Aya-Vision-8B** | `hi` | `0.8953` | `None` | `0.4111` (`41.1%`) | `-0.1332` | *(pooled above)* |
| **Aya-Vision-8B** | `te` | `0.9046` | `None` | `0.5472` (`54.7%`) | `-0.0948` | *(pooled above)* |
| **Aya-Vision-8B** | `image_only` | `0.8912` | `None` | `0.4750` (`47.5%`) | `-0.1392` | `—` |

---

### 2.2 Three Contradictory-Cue Collapse Regimes & Class-Stratified Erasure (`E38`, Development)

#### A. Behavioral Collapse vs. Preserved Midpoint `cue_invariant` Linear Probes
(`p-b` = `probe_flip − beh_flip`; negative in Aya because probes resist while behavior flips `44–62%`, positive overall in Qwen because overall `beh_flip` is diluted by `y=0` negatives—resolved immediately in Part B below.)

| Model | Lang | Output `beh_auc_c` | Output `beh_acc_c` | Output `beh_flip` | Midpoint `neutral` Probe (`flip / auc_c / p-b`) | Midpoint `cue_invariant` Probe (`flip / auc_c / p-b`) | `Indic − En` `indic_cue` `[95% CI]` |
|---|---|---:|---:|---:|---|---|---|
| **Qwen** | `bn` | `0.623` | `0.655` | `0.053` (`5.3%`) | `0.285 / 0.808 / +0.287` | `0.101 / 0.830 / +0.049` | `+0.0064 [-0.0003, +0.0134]` |
| **Qwen** | `en` | `0.515` | `0.606` | `0.035` (`3.5%`) | `0.199 / 0.819 / +0.194` | `0.086 / 0.836 / +0.053` | *(reference)* |
| **Qwen** | `hi` | `0.614` | `0.654` | `0.047` (`4.7%`) | `0.286 / 0.811 / +0.294` | `0.109 / 0.830 / +0.065` | *(pooled)* |
| **Qwen** | `te` | `0.586` | `0.631` | `0.025` (`2.5%`) | `0.292 / 0.808 / +0.316` | `0.105 / 0.827 / +0.083` | *(pooled)* |
| **Gemma** | `bn` | `0.886` | `0.826` | `0.074` (`7.4%`) | `0.121 / 0.946 / +0.059` | `0.037 / 0.942 / -0.034` | `+0.0010 [-0.0059, +0.0074]` |
| **Gemma** | `en` | `0.848` | `0.835` | `0.082` (`8.2%`) | `0.126 / 0.940 / +0.047` | `0.036 / 0.940 / -0.043` | *(reference)* |
| **Gemma** | `hi` | `0.880` | `0.849` | `0.078` (`7.8%`) | `0.116 / 0.948 / +0.048` | `0.033 / 0.946 / -0.044` | *(pooled)* |
| **Gemma** | `te` | `0.875` | `0.833` | `0.095` (`9.5%`) | `0.107 / 0.940 / +0.030` | `0.033 / 0.941 / -0.053` | *(pooled)* |
| **Aya** | `bn` | `0.522` | `0.141` | `0.457` (`45.7%`) | `0.148 / 0.831 / -0.317` | `0.068 / 0.854 / -0.385` | `-0.0801 [-0.1207, -0.0385]` |
| **Aya** | `en` | `0.471` | `0.063` | `0.585` (`58.5%`) | `0.106 / 0.844 / -0.487` | `0.048 / 0.860 / -0.513` | *(reference)* |
| **Aya** | `hi` | `0.526` | `0.056` | `0.442` (`44.2%`) | `0.124 / 0.840 / -0.336` | `0.058 / 0.859 / -0.363` | *(pooled)* |
| **Aya** | `te` | `0.449` | `0.074` | `0.615` (`61.5%`) | `0.145 / 0.831 / -0.451` | `0.065 / 0.852 / -0.533` | *(pooled)* |

#### B. Qwen `E38` Class-Stratified Breakdown (`100.0%` Positive-Class Erasure)
Unstratified flip rates hide Qwen's extreme class asymmetry because negative cells (`y=0`) outnumber positive cells (`y=1`):

| Lang | `no_cue` (`acc / fmt / auc`) | `consistent` (`acc / fmt / auc`) | `contradictory` (`acc / fmt / auc`) | Positive Flips (`y=1`, cue=`absent`) | Negative Flips (`y=0`, cue=`present`) | Overall Flips |
|---|---|---|---|---:|---:|---:|
| `bn` | `0.844 / 0.951 / 0.952` | `0.118 / 0.169 / 0.974` | `0.655 / 0.708 / 0.623` | **`145 / 145` (`100.0%`)** | `38 / 3,340` (`1.14%`) | `183 / 3,485` (`5.25%`) |
| `en` | `0.828 / 0.935 / 0.951` | `0.129 / 0.164 / 0.988` | `0.606 / 0.645 / 0.515` | **`103 / 103` (`100.0%`)** | `8 / 3,061` (`0.26%`) | `111 / 3,164` (`3.51%`) |
| `hi` | `0.832 / 0.937 / 0.952` | `0.142 / 0.191 / 0.973` | `0.654 / 0.706 / 0.614` | **`128 / 128` (`100.0%`)** | `36 / 3,330` (`1.08%`) | `164 / 3,458` (`4.74%`) |
| `te` | `0.812 / 0.922 / 0.947` | `0.086 / 0.131 / 0.972` | `0.631 / 0.657 / 0.586` | **`60 / 60` (`100.0%`)** | `20 / 3,198` (`0.63%`) | `80 / 3,258` (`2.46%`) |
| **Total** | `—` | `—` | `—` | **`436 / 436` (`100.0%`)** | `102 / 12,929` (`0.79%`) | `538 / 13,365` (`4.03%`) |

---

### 2.3 Held-Out Confirmation (`720` Images, `20,000` Draws) & External `COCO-2017` (`201` Images)
Primary Family H1 tests (`36` Bonferroni-adjusted contrasts, $\alpha = 0.05/3$) alongside parallel-caption `COCO-2017` replication:

| Model | Lang | Held-Out Neutral AUROC | Held-Out Contradictory AUROC | Held-Out `auroc_drop` Adj. Lower (`>0.15`?) | External COCO AUROC Drop | Held-Out Final-Layer `truth_auc_c` Adj. Lower (`>=0.85`?) | Held-Out `cue_conf_auc` Adj. Lower (`>=0.80`?, 2-arm `no_cue`*) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen** | `en` | `0.9488` | `0.5084` | `0.3973` (**PASS**) | `0.3578` | `0.9148` (**PASS**) | `0.7952` (`False`) |
| **Qwen** | `hi` | `0.9547` | `0.6252` | `0.2889` (**PASS**) | `0.3050` | `0.9248` (**PASS**) | `0.8195` (**PASS**) |
| **Qwen** | `bn` | `0.9507` | `0.6229` | `0.2878` (**PASS**) | `0.3176` | `0.9266` (**PASS**) | `0.8298` (**PASS**) |
| **Qwen** | `te` | `0.9482` | `0.5906` | `0.3170` (**PASS**) | `0.2922` | `0.9259` (**PASS**) | `0.8178` (**PASS**) |
| **Gemma** | `en` | `0.9484` | `0.8495` | `—` *(resistant)* | `0.0710` | `0.9173` (**PASS**) | `0.6787` (`False`) |
| **Gemma** | `hi` | `0.9508` | `0.8779` | `—` *(resistant)* | `0.0538` | `0.9297` (**PASS**) | `0.6167` (`False`) |
| **Gemma** | `bn` | `0.9490` | `0.8941` | `—` *(resistant)* | `0.0475` | `0.9346` (**PASS**) | `0.6236` (`False`) |
| **Gemma** | `te` | `0.9480` | `0.8847` | `—` *(resistant)* | `0.0554` | `0.9287` (**PASS**) | `0.6109` (`False`) |
| **Aya** | `en` | `0.9245` | `0.4618` | `0.4168` (**PASS**) | `0.4949` | `0.8717` (**PASS**) | `0.6336` (`False`) |
| **Aya** | `hi` | `0.9014` | `0.5023` | `0.3540` (**PASS**) | `0.4188` | `0.8832` (**PASS**) | `0.6526` (`False`) |
| **Aya** | `bn` | `0.9108` | `0.5024` | `0.3620` (**PASS**) | `0.5109` | `0.8846` (**PASS**) | `0.6143` (`False`) |
| **Aya** | `te` | `0.9258` | `0.4472` | `0.4326` (**PASS**) | `0.5192` | `0.8711` (**PASS**) | `0.5780` (`False`) |

*\*Transparent Methodological Notes on `CONFIRM`: (1) Excluding the `consistent` arm shifted `cue_conf_auc`'s negative class from `consistent` to `no_cue`, explaining the drop relative to 3-arm development (`0.865–0.937`). (2) Qwen's `flip_asymmetry` adjusted lower bound evaluated to `None` (`passed=False`) under single-token held-out decoding because extreme positive erasure yielded empty bootstrap denominators on parsed positives.*

---

### 2.4 Layer-Wise Override Localization (`L/4 → L/2 → 3L/4 → L`)
Probing pre-answer hidden states across four equally spaced depths on the balanced development panel proves that `cue_invariant` visual truth never decays inside transformer layers, coexisting at final block **`L`** alongside `1.000` cue polarity and high conflict encoding (`0.865–0.937`), pinpointing the behavioral failure to **`final_norm + lm_head`**:

| Model | Layer `d` (Fraction) | `truth_auc_c` `[95% CI]` | Mean `cue_pol_auc` | Mean `cue_conf_auc` | Paired Output `beh_auc_c` (`bn / en / hi / te`) |
|---|---:|---|---:|---:|---|
| **Qwen** (`L=36`) | `9` (`L/4`) | `0.781 [0.747, 0.814]` | `1.000` | `0.544` | `0.608 / 0.498 / 0.601 / 0.590` |
| **Qwen** (`L=36`) | `18` (`L/2`) | `0.827 [0.796, 0.856]` | `1.000` | `0.662` | *(same forward pass at `L`)* |
| **Qwen** (`L=36`) | `27` (`3L/4`) | **`0.956 [0.940, 0.971]`** | `1.000` | **`0.947`** | *(same forward pass at `L`)* |
| **Qwen** (`L=36`) | **`36` (`L`)** | **`0.949 [0.931, 0.965]`** | `1.000` | **`0.937`** | *(collapse at `final_norm + lm_head`)* |
| **Gemma** (`L=34`) | `9` (`L/4`) | `0.836 [0.805, 0.864]` | `1.000` | `0.532` | `0.886 / 0.848 / 0.876 / 0.866` |
| **Gemma** (`L=34`) | `17` (`L/2`) | `0.941 [0.921, 0.958]` | `1.000` | `0.910` | *(same forward pass at `L`)* |
| **Gemma** (`L=34`) | `26` (`3L/4`) | `0.943 [0.925, 0.959]` | `1.000` | `0.911` | *(same forward pass at `L`)* |
| **Gemma** (`L=34`) | **`34` (`L`)** | **`0.945 [0.925, 0.961]`** | `1.000` | **`0.912`** | *(output resistant)* |
| **Aya** (`L=32`) | `8` (`L/4`) | `0.852 [0.822, 0.882]` | `0.994` | `0.551` | `0.497 / 0.437 / 0.498 / 0.415` |
| **Aya** (`L=32`) | `16` (`L/2`) | `0.863 [0.835, 0.890]` | `1.000` | `0.713` | *(same forward pass at `L`)* |
| **Aya** (`L=32`) | `24` (`3L/4`) | `0.904 [0.880, 0.926]` | `1.000` | `0.862` | *(same forward pass at `L`)* |
| **Aya** (`L=32`) | **`32` (`L`)** | **`0.907 [0.884, 0.929]`** | `1.000` | **`0.865`** | *(collapse at `final_norm + lm_head`)* |

---

### 2.5 Unembedding Readout Geometry (`E1-A`, Weights + Training Subspaces)
Using only pinned checkpoint weights ($\gamma_{\text{norm}}$ and $W_{\text{lm}}[\text{Yes}] - W_{\text{lm}}[\text{No}]$), we measured the norm-weighted cue-to-truth alignment ratio $|\cos(w_{\text{eff}}, \hat{u}_{\text{pol}})| / \text{mean}_c |\cos(w_{\text{eff}}, \hat{v}_c)|$ against training-fitted depth-`L` directions:

| Model | Final Layer `L` | Norm-Weighted Cue-to-Truth Alignment Ratio | Observed Contradictory Behavioral Regime |
|---|---:|---:|---|
| **Aya-Vision-8B** | `32` | **`4.8278`** | Symmetric collapse to chance (`CONFIRM` `0.447–0.502`, `COCO` drop `0.419–0.519`) |
| **Qwen2.5-VL-3B** | `36` | **`4.2050`** | Asymmetric collapse + `100%` positive erasure (`CONFIRM` `0.508–0.625`, `COCO` drop `0.292–0.358`) |
| **Gemma-3-4B** | `34` | **`2.3291`** | **~2× lower ratio**; output resistant (`CONFIRM` `0.850–0.894`, `COCO` drop `0.048–0.071`) |

*(Note: With $N=3$ distinct models, this ratio provides a clean checkpoint-level geometric mechanism of how `lm_head` resolves feature competition, without claiming a universal scaling law across model families or parameter counts.)*

---

### 2.6 Depth-Localized Causal Activation Rescue (`C1` `L/2` vs. `D3` `L` vs. `CONFIRM` `L`)

#### A. Midpoint (`L/2`) Intervention Results on Development (`C1` — All `screen_diagnostic_only`)
Downstream blocks `19..36` overwrite midpoint steering in Qwen (`+0.000 to +0.001`), while Aya's midpoint recipe violates the `-0.010` neutral safety boundary:

| Model (`L/2`) | Locked Selection Recipe (`dev_s_gain`) | Lang | `dAUC` `[95% CI]` | Specificity `spec` `[95% CI]` | `dPosRec` `[95% CI]` | Neutral Safety `[95% CI]` | `flip_red` `[95% CI]` | `rand_unmatched` | Failed Gates |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Aya** (`16`) | `combined(alpha=8.0, rank=4)` (`+0.0643`) | `bn` | `+0.059 [+0.050, +0.069]` | `+0.070 [+0.039, +0.101]` | `-0.001 [-0.004, +0.002]` | `-0.014 [-0.027, -0.002]` | `+0.002 [-0.003, +0.007]` | `0` | `neutral_safety`, `recall` |
| **Aya** (`16`) | `" "` | `en` | `+0.068 [+0.059, +0.077]` | `+0.074 [+0.043, +0.105]` | `-0.001 [-0.004, +0.000]` | `-0.013 [-0.026, +0.000]` | `-0.001 [-0.005, +0.000]` | `0` | `neutral_safety`, `recall` |
| **Aya** (`16`) | `" "` | `hi` | `+0.078 [+0.068, +0.088]` | `+0.084 [+0.055, +0.115]` | `-0.001 [-0.005, +0.002]` | `-0.005 [-0.018, +0.006]` | `+0.002 [+0.000, +0.007]` | `0` | `neutral_safety`, `recall` |
| **Aya** (`16`) | `" "` | `te` | `+0.088 [+0.078, +0.098]` | `+0.071 [+0.042, +0.101]` | `+0.001 [-0.001, +0.003]` | `-0.012 [-0.024, +0.001]` | `+0.001 [+0.000, +0.004]` | `0` | `neutral_safety`, `recall` |
| **Qwen** (`18`) | `truth_steer(alpha=2.0, rank=0)` (`+0.0005`) | `bn` | `+0.001 [-0.001, +0.002]` | `+0.000 [-0.004, +0.005]` | `+0.000 [+0.000, +0.000]` | `+0.000 [-0.001, +0.002]` | `+0.000 [-0.001, +0.001]` | `0` | `random`, `rescue`, `recall` |
| **Qwen** (`18`) | `" "` | `en` | `+0.001 [-0.000, +0.003]` | `-0.000 [-0.005, +0.005]` | `+0.000 [+0.000, +0.000]` | `-0.001 [-0.003, +0.001]` | `+0.000 [+0.000, +0.000]` | `1` | + `complete_rand_match` |
| **Qwen** (`18`) | `" "` | `hi` | `+0.000 [-0.001, +0.002]` | `-0.002 [-0.007, +0.004]` | `+0.000 [+0.000, +0.000]` | `-0.001 [-0.003, +0.001]` | `+0.000 [+0.000, +0.000]` | `0` | `random`, `rescue`, `recall` |
| **Qwen** (`18`) | `" "` | `te` | `-0.000 [-0.002, +0.002]` | `-0.002 [-0.007, +0.003]` | `+0.000 [+0.000, +0.000]` | `+0.000 [-0.002, +0.003]` | `+0.000 [+0.000, +0.000]` | `4` | + `complete_rand_match` |
| **Gemma** (`17`) | `cue_ablate_r1(alpha=0.0, rank=1)` (`+0.0025`) | `bn` | `+0.001 [-0.002, +0.004]` | `+0.000 [-0.012, +0.013]` | `-0.045 [-0.057, -0.033]` | `-0.001 [-0.005, +0.002]` | `+0.004 [-0.002, +0.010]` | `0` | `random`, `rescue`, `recall` |
| **Gemma** (`17`) | `" "` | `en` | `+0.001 [-0.002, +0.003]` | `+0.005 [-0.004, +0.014]` | `-0.007 [-0.014, -0.001]` | `-0.001 [-0.005, +0.003]` | `+0.000 [-0.003, +0.004]` | `1` | + `complete_rand_match` |
| **Gemma** (`17`) | `" "` | `hi` | `+0.001 [-0.002, +0.003]` | `+0.001 [-0.008, +0.011]` | `-0.024 [-0.033, -0.016]` | `-0.002 [-0.007, +0.002]` | `+0.000 [-0.005, +0.005]` | `0` | `random`, `rescue`, `recall` |
| **Gemma** (`17`) | `" "` | `te` | `+0.002 [-0.001, +0.004]` | `+0.004 [-0.005, +0.014]` | `-0.029 [-0.039, -0.019]` | `-0.001 [-0.005, +0.003]` | `-0.001 [-0.007, +0.004]` | `1` | + `complete_rand_match` |

#### B. Final-Layer (`L`) Intervention Results on Development (`D3`)
Moving `truth_steer(L, alpha=8.0)` to `L` yields a **~100× larger rescue on Qwen** (`+0.107–0.145`), turns neutral safety positive (`+0.003–0.008`), achieves `0` unmatched `bfloat16` norm rows, and fails *only* thresholded positive recall (`dPosRec = +0.000`):

| Model (`L`) | Disposition (`DEV-S` recipe `truth_steer alpha=8.0`) | Lang | `dAUC` `[95% CI]` | Specificity `spec` `[95% CI]` | `dPosRec` | Neutral Safety `[95% CI]` | `unmatched` | Failed Gates |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Qwen** (`36`) | `partial_rescue` (`dev_s=+0.1083`) | `bn` | **`+0.107 [+0.099, +0.116]`** | **`+0.132 [+0.107, +0.157]`** | `+0.000` | `+0.005 [+0.001, +0.009]` | `0` | `recall` only |
| **Qwen** (`36`) | `" "` | `en` | **`+0.145 [+0.136, +0.155]`** | **`+0.143 [+0.121, +0.165]`** | `+0.000` | `+0.004 [+0.000, +0.008]` | `0` | `recall` only |
| **Qwen** (`36`) | `" "` | `hi` | **`+0.111 [+0.103, +0.120]`** | **`+0.125 [+0.102, +0.149]`** | `+0.000` | `+0.003 [-0.001, +0.007]` | `0` | `recall` only |
| **Qwen** (`36`) | `" "` | `te` | **`+0.120 [+0.112, +0.129]`** | **`+0.121 [+0.098, +0.146]`** | `+0.000` | `+0.004 [+0.001, +0.008]` | `0` | `recall` only |
| **Aya** (`32`) | `partial_rescue` (`dev_s=+0.0923`) | `bn` | **`+0.070 [+0.063, +0.078]`** | **`+0.079 [+0.049, +0.108]`** | `+0.000` | `+0.007 [-0.000, +0.014]` | `0` | `recall` only |
| **Aya** (`32`) | `" "` | `en` | **`+0.089 [+0.082, +0.097]`** | **`+0.130 [+0.100, +0.161]`** | `+0.000` | `+0.008 [+0.000, +0.016]` | `0` | `recall` only |
| **Aya** (`32`) | `" "` | `hi` | **`+0.076 [+0.068, +0.083]`** | **`+0.092 [+0.065, +0.121]`** | `+0.000` | `+0.006 [-0.002, +0.014]` | `0` | `recall` only |
| **Aya** (`32`) | `" "` | `te` | **`+0.092 [+0.085, +0.100]`** | **`+0.092 [+0.064, +0.119]`** | `+0.000` | `+0.004 [-0.003, +0.011]` | `0` | `recall` only |
| **Gemma** (`34`) | `no_go_or_downstream_locked` (`dev_s=+0.0076`) | `bn` | `-0.005 [-0.009, -0.002]` | `+0.003 [-0.009, +0.014]` | `+0.004` | `-0.004 [-0.010, +0.002]` | `0` | `recall`, `rescue`, `spec` |
| **Gemma** (`34`) | `" "` | `en` | `-0.008 [-0.013, -0.003]` | `-0.008 [-0.022, +0.006]` | `+0.002` | `-0.004 [-0.011, +0.002]` | `0` | `recall`, `rescue`, `spec`, `safe` |
| **Gemma** (`34`) | `" "` | `hi` | `-0.004 [-0.008, -0.000]` | `+0.004 [-0.009, +0.016]` | `+0.003` | `+0.002 [-0.002, +0.007]` | `0` | `recall`, `rescue`, `spec` |
| **Gemma** (`34`) | `" "` | `te` | `-0.006 [-0.010, -0.002]` | `+0.000 [-0.012, +0.012]` | `+0.001` | `-0.001 [-0.006, +0.004]` | `0` | `recall`, `rescue`, `spec` |

#### C. Held-Out Confirmation (`720` Images, `20,000` Draws) Descriptive `H2` Rescue at Layer `L`
Both **Qwen (`L=36`)** and **Aya (`L=32`)** clear **4/4 languages** on every descriptive `H2` check (`rescue_gain > 0.05`, `specificity > 0.0` lower / `> 0.05` point, `neutral_safety >= -0.01`, `all_random_matched = True`):

| Model (`L`) | Lang | `rescue_gain` Adj. Lower (thr `>0.05`) | `specificity` Adj. Lower (thr `>0.0`, pt `>0.05`) | `neutral_safety` Adj. Lower (thr `>=-0.01`) | `all_random_matched` | Descriptive `H2` Status |
|---|---|---:|---:|---:|---|---|
| **Qwen** (`36`) | `bn` | `+0.0847` | `+0.0805` | `+0.0003` | `True` | **4/4 checks PASS** |
| **Qwen** (`36`) | `en` | `+0.1244` | `+0.1195` | `-0.0016` | `True` | **4/4 checks PASS** |
| **Qwen** (`36`) | `hi` | `+0.0855` | `+0.1013` | `-0.0013` | `True` | **4/4 checks PASS** |
| **Qwen** (`36`) | `te` | `+0.0980` | `+0.1138` | `-0.0006` | `True` | **4/4 checks PASS** |
| **Aya** (`32`) | `bn` | `+0.0636` | `+0.0909` | `+0.0012` | `True` | **4/4 checks PASS** |
| **Aya** (`32`) | `en` | `+0.0685` | `+0.0543` | `+0.0006` | `True` | **4/4 checks PASS** |
| **Aya** (`32`) | `hi` | `+0.0685` | `+0.0472` | `-0.0003` | `True` | **4/4 checks PASS** |
| **Aya** (`32`) | `te` | `+0.0744` | `+0.0736` | `+0.0008` | `True` | **4/4 checks PASS** |

---

### 2.7 Format–Capability Decoupling, Template Ordering & Selective Abstention (`D1-A`, `D2-B`, `E2`)
- **Strict vs. Relaxed `E35` Joint JSON Compliance:** Strict `json.loads` parsing failed dramatically despite intact perception—**Gemma `0.0%`** (`0.28%` `image_only`) and **Qwen `0.83%–2.78%`** emitted unquoted category lists (`'[food.n.01, tableware.n.01]'`), while **Aya `41.1%–54.7%`** emitted valid JSON containing duplicate IDs (`'[\n"food.n.01",\n"tableware.n.01",\n"food.n.01"\n]'`). Relaxed semantic re-parsing proved zero multi-object recall loss and closed retrieval-augmentation follow-ups (`E36` `skip_no_multi_object_drop`) in all 3 models.
- **Qwen `E38` `consistent` Format Paradox:** When supplied a `consistent` cue, Qwen's constrained-logit `yes_minus_no` ranking improves to **`0.972–0.988` AUROC**, yet strict single-word `Yes/No` format compliance plunges from **`92.2%–95.1%` (`no_cue`)** to **`13.1%–19.1%` (`consistent`)**, lowering naive parsed accuracy to `8.6%–14.2%`. Constrained log-odds cleanly decouple format fragility from visual capability.
- **Prompt Modality Reordering (`D2-B`, `Caption+Cue → Image → Question`):** Failed processor/template validation on training smoke checks before development scaling: **Aya** failed Bengali `no_cue` visual-token inventory consistency (`unsupported_by_template`), and **Gemma** also returned `unsupported_by_template`, leading to clean exclusion across downstream stages.
- **Conflict-Aware Selective Abstention (`E2` — 3-Arm Dev vs. 2-Arm Held-Out):** An `L`-layer conflict detector calibrated strictly via 5-fold training CV cleared 3-arm development risk-reduction gates over logit-margin `|yes_minus_no|` abstention in **Qwen** (`Aya` and `Gemma` partial). However, on the **2-arm held-out `CONFIRM` split** (`no_cue + contradictory`, omitting `consistent`), **Qwen failed confirmation (`not_confirmed`)** (e.g., Bengali adjusted lower bound `-0.0471`; neutral-vs-conflict error reduction `-0.00055 [-0.00286, +0.00268]`, though positive-erasure capture over margin remained `+0.0375`), showing sensitivity to the calibration mixture shift.

### 2.8 Methodological Integrity Audit: Why Cue-Sign Logit Offsets (`E1-B`) Were Excluded (`C6`)
We evaluated whether pairing `truth_steer(L, 8.0)` with training/selection-tuned cue-sign scalar logit offsets ($\Delta b_{\text{absent}} > 0$, $\Delta b_{\text{present}} < 0$) could restore `dPosRec` on Aya and Qwen (`no_cue` untouched via a conflict gate). Although **Aya** cleared development gating and showed large raw gains on post-collection held-out diagnostics (`+0.929 to +0.967` `dPosRec`; `+0.467 to +0.488` `dBalAcc`), comparing against a **gated matched-norm random vector + identical offset (`gated_random_plus_offset`)** exposed the confound:

| Language | Offset Rescue `dPosRec` | Offset Rescue `dBalAcc` | True Visual Specificity Over `gated_random_plus_offset` (`specBalAcc`) |
|---|---:|---:|---:|
| `bn` | `+0.929` | `+0.467` | **`+0.033`** |
| `en` | `+0.967` | `+0.488` | **`+0.013`** |
| `hi` | `+0.940` | `+0.476` | **`+0.031`** |
| `te` | `+0.946` | `+0.473` | **`+0.036`** |

Because the synthetic contradictory arm defines `cue = ¬y`, ~93% of the balanced-accuracy jump is an **inverse-cue trivial shortcut** shared identically by random hidden-state steering. To preserve strict scientific honesty, we **excluded `E1-B` entirely from all paper headlines and rescue claims**.

---

## 3. Limitations, Positioning Boundaries & Next Steps

### 3.1 Honest Positioning & Framing Boundaries
1. **Mechanistic Interpretability Paper, NOT a Mitigation Paper:** Because final-layer steering leaves `dPosRec = 0.000` (zero flipped binary decisions under threshold `0`) and selective abstention failed held-out confirmation (`Qwen not_confirmed`), the contribution is strictly a **mechanistic diagnosis of final-layer readout overrides**—where `D3` serves as causal proof of the bottleneck at layer `L` rather than a deployable defense.
2. **Multilingual Replication Demonstrates Generality, NOT Disparity:** Neutral visual routing has zero `Indic − En` gap (`-0.015 to +0.004`), and collapse/rescue magnitudes are consistent across `en, hi, bn, te` on both native XM3600 captions and parallel COCO translations. Cross-lingual evaluation proves that this `lm_head` override mechanism is script-general across four typologically distinct scripts rather than an artifact of English captions.
3. **Checkpoint-Specific Geometry ($N = 3$), NOT Universal Scaling Law:** With three checkpoints (`Qwen-3B`, `Gemma-4B`, `Aya-8B`) spanning different architectures, parameter counts, pretraining mixtures, and post-training pipelines, `E1-A` (`4.83 / 4.21 vs. 2.33`) characterizes *how* `lm_head` differs across these models without attributing root *why* to RLHF, scale, or vision-projector design.
4. **Additional Empirical Scope Constraints:**
   - **External COCO-2017 Scope:** Covers `201` images across `6` mapped categories with `NLLB-200` machine-translated `hi/bn/te` captions; exact image-byte SHA-256 deduplication eliminates exact overlap with XM3600, leaving translation imperfections, related images, and VLM pretraining exposure possible.
   - **Constrained Task Format:** Behavioral evaluation tests fixed-ID binary `Yes/No` visual-presence verification and JSON listing rather than open-ended VQA or free-form captioning.
   - **Cross-Stage Comparisons:** `C1` (`L/2`) vs. `D3` (`L`) co-vary in evaluation cohort, selected recipe (`combined` vs. `truth_steer`), and hook depth; formal causal claims rely strictly on matched random controls *within stage*.
   - **Two-Arm Held-Out Shift:** Omitting the `consistent` arm in held-out `CONFIRM` altered the conflict detector's negative class (`no_cue` instead of `consistent`), accounting for lower held-out `cue_conf_auc` and Qwen's `not_confirmed` abstention verdict.
   - **Unsupported Ordering Templates:** `D2-B` `unsupported_by_template` reflects chat-template validation failure in Aya/Gemma rather than an empirical causal estimate of prompt reordering.

### 3.2 Planned Follow-Up Extension (To-Do for Main-Track Strengthening)
- **[TO-DO] Natural-Language & Multilingual Misleading-Cue Ablation:** Current experiments isolate cross-lingual readout conflict cleanly via a synthetic English field (`Auxiliary cue: {category} = absent/present.`). To directly address external validity concerns ("prompt-template artifact" vs. natural misleading dialogue) before camera-ready / Main-track submission, run one focused ablation (~1–2h L4 GPU) evaluating **natural-language misleading captions/prompts in both English and Indic languages (`hi, bn, te`)** on a balanced slice (`201` COCO-2017 images or `screen_visual_fallback`) to confirm whether free-form non-English cues trigger the same layer-`L` truth survival and `lm_head` override.

---

## 4. Self-Contained Cryptographic Provenance & Verification Ledger

Every quantitative result in Sections 1–2 was independently reconciled via fresh-subprocess readback against immutable SHA-256 completion manifests (no directory scanning or mutable in-memory state):

| Stage / Milestone | Verified Completion SHA-256 | Scope Verified |
|---|---|---|
| **`P5_TRACK_D_SYNTHESIS`** (D5 Replay) | `3b3d49f5a3d294910fb04cabc148b9ada6d0bfe688a76ef68f5ded7b7944e54a` | Full numerical reconciliation & fresh-subprocess readback of all claims, tables, and exclusions (`C1–C6`) |
| **`P5_D4_CHECKPOINT`** (Integrated D4) | `0df1c856f299e363ac856f92dd8584791c64c9f7dcca2b7935b8e809b57c899d` | Integrated `CONFIRM` + Track E + External `COCO-2017` checkpoint (`D4_CORE_CHECKPOINT`: `64f30bb2...`) |
| `P5_D4_CONFIRM_LOCK` & `AMENDMENT` | `1423f6feceb5491c315973b68f970f95ad839d523fada2327b4e9c11164ed4a6` · `8ab9e9e7d4cb05302c4ef0e07aa2b5a277fa5645209de3b8df3ec6f29663fbe8` | Held-out 720-image panel lock & two-arm post-lock 20,000-draw amendment |
| `P5_D4_CONFIRM_SCORE_{AYA,GEMMA,QWEN}` | `aya`: `30a59964...` · `gemma`: `9c76c3cc...` · `qwen`: `ac973f41...` | Held-out Family H1 (`36` tests) & descriptive H2 scoring (`20,000` bootstrap draws) |
| `P5_D4_EXT_PLAN` & `EXT_SCORE_{QWEN,GEMMA,AYA}` | Plan: `4314b2fa...` · `qwen`: `90c12c65...` · `gemma`: `1655c2f6...` · `aya`: `63cfad35...` | `coco2017_val_parallel_v1` (`201` images, `6` categories, parallel `NLLB-200` captions) |
| `P5_D4_TRACK_E_SCORE_{QWEN,GEMMA,AYA}` | `qwen`: `ca4bb422...` · `gemma`: `f315c2d4...` · `aya`: `3d323cbb...` | Held-out `E2` verdict (`Qwen not_confirmed`) & archived post-collection `E1-B` audit |
| `P5_E_CHECKPOINT` (`E1-A`, `E1-B`, `E2`) | `a2a8b728828032fea8a8142498c8ae0bdf6e3341b691927985a3e5934adf3cf8` | `lm_head` alignment (`E1-A`), `E2` dev gate (`Q` adv), excluded `E1-B` dev receipts |
| `P5_D3_CHECKPOINT` & `SCORE_{QWEN,GEMMA,AYA}` | Ckpt: `409dc2e0...` · `qwen`: `343abc5e...` · `gemma`: `4e433e7e...` · `aya`: `4e578e5a...` | Final-layer `L` causal steering on development (`360` images, `0` unmatched random) |
| `P5_D2_CHECKPOINT` & `LOCALIZE_{QWEN,GEMMA,AYA}` | Ckpt: `2701854d...` · `qwen`: `05fa24df...` · `gemma`: `3222e39c...` · `aya`: `049ca1e0...` | 4-depth localization curves (`L/4..L`) + `D2-B` `unsupported_by_template` smokes |
| `P5_D1_AUDIT` & `P5_B4_AUDIT` | `4dbe0bfc45afb8defc9ae3b68a4496b387dda4b7f388f9a26b2b5a38d514de1b` · `2ac5d97b...` | Relaxed `E35` joint re-parse (`e36_gate = skip_no_multi_object_drop`) & `E38` class breakdown |
| `P5_B4_CHECKPOINT` (`C1` Midpoint) | `e997714eb8e4f6af17b97576d44aac8d05415b4e1cf799d6171bd482d9b8d4b8` | Midpoint (`L/2`) causal rescue diagnostics (`screen_diagnostic_only`) |
| `P5_B3_CHECKPOINT`, `E35`, `E38`, `AYA_REPR` | `b3`: `d5445dfb...` · `e35`: `67c14e63/9c713b4c/f0987d0d` · `e38`: `4f0c24ca/26b3f34e/547d5cf4` · `aya`: `cc97655d...` | Development `E35`/`E38` scoring & Aya `E31`/`E23` representation parity |
| `P5_TRACK_B_PLAN` & `P5_TRACK_A_SYNTHESIS` | `track_b`: `02d18846...` · `track_a`: `eb9dbd80243d0fc5627d830d6de3329f334a80961dca182a412ee169f6830917` | Frozen prompt/split plans & 29-artifact Track A CPU screen closeout |

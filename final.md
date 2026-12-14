# Candidate Paper Directions (Dirs 1–5) & Go/No-Go Roadmap

Prepared 26 November 2026. This document consolidates five plausible, ARR-level research trajectories built by recombining completed preliminary (`E01–E46`) and post-preliminary (`P1–P4`) findings—without anchoring to the earlier pooling-portability headline. **Direction 3** is selected as the primary trajectory (**Track B** in [P5.md](P5.md)), while **Directions 1, 2, 4, and 5** undergo fast, zero-GPU CPU go/no-go screening (**Track A** in [P5.md](P5.md)) to determine which survive as standalone papers or direct inputs to Direction 3.

> **Note on existing docs.** [directions.md](directions.md) is left untouched as the historical post-preliminary record. See [synthesis.md](synthesis.md), [experiments.md](experiments.md), [phase1.md](phase1.md), [phase2.md](phase2.md), [phase3.md](phase3.md), [prelim.md](prelim.md), [M1.md](M1.md), and [M2.md](M2.md) for the underlying artifacts and references.

---

## Summary Comparison & Triage Matrix

| Dir | Title / Core Thesis | Primary Compute | Fast CPU Go/No-Go Check | Role Relative to Dir 3 |
|---|---|---|---|---|
| **Dir 1** | Label-Free Covariate Calibration Beats Supervised Target Calibration | Mostly CPU (Aya `DEV-C`/`SCREEN` L4 if Go) | Logit-only normalization vs. `E11_diag + source_dev_c` on Qwen/Gemma (+ `E20` check) | Standalone calibration paper, or 1-table confidence bridge to `E35` Yes/No log-odds |
| **Dir 2** | Modality-Shortcut Asymmetry: Why English Probes Transfer Worse to Indic than Indic to English | CPU first (cached features) | Source-language stratification of `E02`/`E23` + `E33` language-ID subspace overlap | **Feeds directly into Dir 3** (explains language-specific routing differences) |
| **Dir 3** | **Encoded in Vision, Lost in Language: The Multilingual Multimodal Routing Bottleneck** *(Chosen Lead)* | L4 GPU + CPU | Already anchored by `E02` (`0.945–0.947`), `E31` (`0.919`), `E23` | **Primary paper** (`E35` + `E38` + inference-time rescue + external check) |
| **Dir 4** | Better Alignment, Worse Transfer: The Geometry–Function Paradox | 100% CPU on cached features | Project out top-$k$ PCs of $\delta = h_{\text{last}} - h_{\text{mean}}$ for $w_{\text{mean}}$ on `Last` + `E13` vs. `E12` | Standalone representation-analysis paper (diagnosis + subspace fix) |
| **Dir 5** | Stable Benchmarks Hide Unstable Decisions: Micro-Level Turnover & Consistency Readouts | 100% CPU on cached features | Post-`E46` head concordance + 3-source consistency-regularized probe on `FIT` → held-out 4th language | Standalone evaluation/robustness paper (or extends to `E35` output flips) |

*(Note: A 6th meta-direction—combining all 5 measurement traps into an evaluation-methodology audit—remains available if multiple tracks yield clean methodological cautions, and unrun reserve cards `E24`/`E27`/`E28` remain optional stress tests.)*

---

## Direction 1: Label-Free Covariate Calibration Beats Supervised Target Calibration

### Core Hook
Cross-lingual VLM readout failures split into two orthogonal failure modes: **ranking** (non-diagonal/subspace mismatch) and **probability calibration** (marginal feature-distribution shift). Because of this dissociation, **unlabeled target input statistics paired with source-only calibration (`E11_diag + source_dev_c`) outperforms 180-label target-supervised calibration (`target_dev_c`)**, while heavier full-covariance alignment (`PCA-CORAL`) actively harms discrimination.

### Existing Evidence to Club
- **`E01` depth divergence ([phase1.md](phase1.md#e01--accessible-category-information-and-transfer-penalties)):** Moving from midpoint to final depth *narrowed* the mean AUROC gap (`0.110 → 0.080` Qwen, `0.062 → 0.042` Gemma) while simultaneously *worsening* the mean log-loss penalty (`0.382 → 0.437` Qwen, `0.231 → 0.365` Gemma).
- **`E11` ranking–loss dissociation ([phase2.md](phase2.md#2-per-model-quantitative-summary-primary-14-category-macro-95-paired-bootstrap-ci)):** Unlabeled diagonal FIT mean/scale adjustment on `caption_mean` recovered `<1.7%` of the residual AUROC gap (`+0.0005` Qwen, `+0.0003` Gemma) yet delivered large **label-free** proper-loss gains (`+0.2013` NLL / `+0.0429` Brier in Qwen; `+0.0662` NLL / `+0.0167` Brier in Gemma).
- **`E17` model-family divergence ([phase2.md](phase2.md#2-per-model-quantitative-summary-primary-14-category-macro-95-paired-bootstrap-ci)):** `source_dev_c` calibration beat the FIT-prior baseline in Gemma (`+0.0556` NLL) but stayed worse than FIT-prior in Qwen (`−0.1003` NLL), whereas 180-label `target_dev_c` recovered `+0.2103` NLL in Qwen and flipped `7.83%` of `0.5`-threshold decisions.
- **`E41` bombshell ([phase3.md](phase3.md#what-the-experiments-establish)):** On midpoint `caption_mean`, label-free `E11_diag + source_dev_c` **beat** 180-label `target_dev_c` by `+0.0738 [0.0682, 0.0791]` NLL in Qwen and `+0.0338 [0.0299, 0.0375]` NLL in Gemma (with AUROC changing by only `+0.0005` and `+0.0003`), while full-covariance `PCA-CORAL` *reduced* AUROC by `−0.0266` (Qwen) and `−0.0109` (Gemma).
- **`E19` / `E44` selective risk ([phase1.md](phase1.md#e19e25--confidence-and-shared-errors), [phase3.md](phase3.md#what-the-experiments-establish)):** `E44` showed retained risk dropping from `18.8% / 13.0%` (`last_caption:raw` in `E19`) to `6.6% / 5.7%` under `caption_mean + E11`, though neither checkpoint cleared the `E44` selective-risk gate at matched nominal `75%` coverage.

### New Experiments Needed (Beyond Go/No-Go)
1. **Replicate `E41` on `CohereLabs/aya-vision-8b`** (requires extracting/scoring `DEV-C` and `SCREEN` midpoint features, since Aya currently caches `FIT`/`DEV-S` features and `P1B`/`P1C`/`P3` scores only) and on a **second benchmark** (ideally parallel captions).
2. **Minimal rank-preserving logit-space normalization ([directions.md](directions.md#six-previously-proposed-directions)):** Compare feature-space `E11_diag` against per-category **logit mean/scale matching** estimated from unlabeled target `FIT` logits at matched data budgets.
3. **Learned correctness readout (`E20`, [prelim.md](prelim.md#e20-learned-correctness-readouts-versus-margin-based-confidence)):** Adapt `S33` (*Shared Doubt*) to test whether pre-answer representations encode transferable decision-correctness signal beyond `max(p, 1−p)`.
4. **Behavioral bridge:** Apply the same label-free target normalization to **native VLM constrained Yes/No log-odds** (`E35`/`E34`) to test whether unlabeled target inputs calibrate actual generated VLM confidence cross-lingually.

### Fast CPU Go/No-Go Test & Decision Rule
- **Test (Zero GPU on Qwen & Gemma):** Run **unlabeled logit-space mean/std matching** alongside `E41`'s `E11_diag + source_dev_c` vs. `target_dev_c` across both depths (`L/2`, `L`) and both poolings, plus **`E20` cross-fitted correctness feasibility** on `FIT`/`DEV-C`/`SCREEN`.
- **Go:** `E11_diag + source_dev_c` maintains a clean win or parity over `target_dev_c` across depths/poolings (and either beats trivial logit-only normalization or reveals *why* feature-space scaling shifts image-level scores differently; plus Aya replicates if triggered).
- **Kill:** Trivial logit-only matching already matches `E11_diag + source_dev_c`, or the effect fails to replicate on Aya / across depths—reducing it to a short note or a 1-table confidence check inside Dir 3.

---

## Direction 2: Why Do English Probes Transfer Worse to Indic Languages Than Indic Probes Transfer to English?

### Core Hook
Standard multilingual lore treats English as the universal transfer hub. Yet across your checkpoints, **English-trained probes are the worst transfer sources**, while **Indic-trained probes transfer cleanly into English**—sometimes even beating English's own within-language diagonal.

### Existing Evidence to Club
- **`E01` directional asymmetry ([phase1.md](phase1.md#e01--accessible-category-information-and-transfer-penalties)):** At midpoint in both Qwen and Gemma, **all three `En → Indic` gaps exceeded their reverse `Indic → En` routes**. Worst midpoint gaps were `En → Bn` (`0.197 [0.175, 0.218]`) in Qwen and `En → Hi` (`0.131 [0.112, 0.151]`) in Gemma; smallest gaps in both models were `Hi → En` (`0.040 [0.028, 0.053]` and `0.020 [0.010, 0.030]`).
- **`CONFIRM` negative-gap exceptions ([synthesis.md](synthesis.md#3-a-residual-transfer-penalty-remains-after-full-caption-pooling)):** Under `last_caption`-trained heads reading `caption_mean` features, 10/12 receiving-language panels retained positive gaps; the **only two exceptions where incoming transfer beat the native diagonal** were **English-target panels** (`−1.48 [−2.27, −0.68]` in Qwen, `−0.83 [−1.44, −0.21]` in Gemma).
- **`E02` / `E03` / `E23` / `E31` modality contrast:** Native captions carry massive shallow lexical signal (`char TF-IDF` `0.850–0.883` AUROC), while image-only visual sites sit at `0.942–0.947`.

### Novel Testable Hypothesis: Modality-Shortcut Asymmetry
Do English probes over-rely on rich English-specific lexical shortcuts (`E03`) or English-specific language subspaces that fail to generalize out-of-language, whereas Indic probes (facing weaker or noisier caption cues / sparser tokenization) are forced to lean more heavily on the **shared visual stream** (`E02`/`E23`/`E31`) or a **language-invariant semantic core**?

### New Experiments Needed
1. **Source-language stratification of visual reliance (CPU on cached outputs):** Stratify `E02` (`image_caption − caption_only` paired gain) and `E23` (swapped-image signed shift toward the shown image) **by source head language** (`en` vs. `hi/bn/te`) and compare against `E03` per-language lexical baselines.
2. **`E33` Language-ID subspace entanglement (CPU on cached features, [prelim.md](prelim.md#e33-auxiliary-language-identity-decodability-and-categorylanguage-subspace-entanglement)):** Fit a 4-way linear language-ID probe (`en/hi/bn/te`) across depths and poolings; measure the fraction of each source category probe's norm inside the 3D language-ID subspace and test rank-3 nullspace projection (`I − U_lang U_lang^T`) vs. random rank-3 projection.
3. **`E32` Leave-one-language-out multi-source & SVD consensus (CPU on cached features, [prelim.md](prelim.md#e32-leave-one-language-out-multi-source-transfer-and-source-consensus-directions)):** Test whether 3-source LOLO pooling or `S39` SVD consensus eliminates the `En → Indic` asymmetry strictly without target labels.
4. **`E37` Mention-proxy sensitivity (CPU, [prelim.md](prelim.md#e37-released-caption-mention-proxy-versus-shared-image-presence-targets-in-english-and-hindi)):** Test in `en`/`hi` whether switching the target from shared image presence to released mention proxies sharpens `En↔Hi` asymmetry.
5. **External parallel-caption control:** Replicate on a parallel/translated caption benchmark (e.g., Multi30k / translated COCO) to separate **intrinsic VLM language-routing asymmetry** from **XM3600 caption-richness asymmetry**.

### Fast CPU Go/No-Go Test & Decision Rule
- **Test (Zero GPU on Qwen & Gemma):** Run (1) source-language stratification of `E02` & `E23`, and (2) `E33` language-ID subspace norm overlap + rank-3 nullspace projection.
- **Go:** Indic probes show systematically **higher visual reliance** (`E02`/`E23`) and/or **lower language-ID subspace entanglement** (`E33`) than English probes in both Qwen and Gemma (and/or rank-3 nullspace projection disproportionately rescues `En → Indic`).
- **Kill:** Visual reliance and language-ID entanglement show no systematic `En` vs. `Indic` split—meaning the asymmetry is largely XM3600 caption-content/coverage noise rather than a clean VLM mechanism.
- **Pairing with Dir 3:** If Go, Dir 2 feeds **directly into Dir 3** by explaining *why* visual-to-text routing behaves differently between English and Indic contexts.

---

## Direction 3: Encoded in Vision, Lost in Language — The Multilingual Multimodal Routing Bottleneck *(Chosen Lead — Track B)*

### Core Hook
Multilingual VLMs **already represent image categories accurately inside their visual encoder (`0.945–0.947`), multimodal projector (`0.942`), and decoder visual tokens (`0.918–0.919`)**, yet fail to route that visual knowledge cleanly into language-conditioned readout positions and **generated answers** across scripts—especially under multi-category joint reporting (`G7`) or conflicting formal cues (`G14`).

### Why This Is the Highest-Ceiling Trajectory
1. **Kills the #1 ARR rejection vector ("frozen probes only, no real VLM behavior"):** Moves directly from internal linear readouts to **actual VLM outputs** (constrained Yes/No log-odds, joint multilabel category-ID reports, and cue-conflict flips).
2. **Weaponizes the caption-text confound instead of hiding from it:** `E02`, `E03`, and `E29`/`E40` showed captions leak category signal (`0.850–0.883` TF-IDF). Pairing internal visual-token states (`0.919`) against `image_only` and `en/hi/bn/te` caption-conditioned outputs isolates **where visual information gets dropped or overridden by text context** (`S24` *Response Wide Shut*, `S05` *Encoded but Not Routed*, `S25` *Mirage Probes*).
3. **Creates an actionable, training-free fix:** Opens the door to inference-time visual-routing interventions (`E36` `T59`/`T60` guidance and visual-token/mean-pooled activation steering) that actually **recover** lost visual grounding in Indic generation.

### Existing Evidence to Club
- **`E02` encoder/projector vs. decoder gap ([phase1.md](phase1.md#e02e04--input-evidence-shallow-predictors-and-pooling)):** Image-only encoder / projector AUROCs (`0.947 / 0.942` Qwen, `0.945 / 0.942` Gemma) outperformed **every** combined-input decoder diagonal (`0.894–0.909`) in all four languages, while Gemma's midpoint image-over-caption gain was only `+0.012`.
- **`E31` decoder visual-token preservation ([phase3.md](phase3.md#what-the-experiments-establish)):** Midpoint decoder visual tokens retained `0.9184` (Qwen) and `0.9190` (Gemma) 4-language mean AUROC, with significant caption-to-visual attention correlations.
- **`E23` pooling-dependent visual sensitivity ([phase3.md](phase3.md#what-the-experiments-establish)):** Holding caption text fixed while swapping images shifted frozen-probe scores toward the shown image significantly more under `caption_mean` (`+0.1190` Qwen, `+0.0847` Gemma over `last_caption`).
- **Aya extension needed:** Aya currently has `FIT`/`DEV-S` combined midpoint features and `P1B`/`P1C`/`P3` `SCREEN`/`CONFIRM` logits, but lacks `E31` (decoder visual tokens + attention mass) and `E23` (swapped-image sensitivity).

### New Experiments (Track B in [P5.md](P5.md))
1. **`E35` Individual vs. Joint Structured Reporting (`G7`, [prelim.md](prelim.md#e35-individual-versus-joint-structured-category-id-reporting-against-frozen-accessibility-g7--ongoing-branch)):**
   - Across `qwen`, `gemma`, and `aya` on `SCREEN` (`en/hi/bn/te` + `image_only`), test (a) individual binary category-ID queries (parsed decision + constrained Yes/No first-token log-odds) and (b) joint multilabel JSON/CSV category-ID reporting stratified by category multiplicity, keeping format failure strictly separate from category error.
   - Pair against `E02`/`E31` visual accessibility and `E01`/`E04` decoder caption probes to measure the exact **Visual State → Caption State → Single-Query → Joint-Report** routing drop per language.
2. **`E38` Contradictory Structured Category-ID Cues (`G14`, [prelim.md](prelim.md#e38-contradictory-structured-category-id-cues-versus-preserved-internal-accessibility-g14--ongoing-branch)):**
   - Append deterministic formal cues (`no_cue`, `consistent_cue`, `contradictory_cue` over the shared category IDs, zero translated prose) across `en/hi/bn/te`.
   - Measure conditional cue-acceptance flip rate alongside frozen no-cue probes and `FIT`-trained cue-invariant probes on pre-answer hidden states (plus decoder visual-token probes) to prove **output capitulation despite intact internal visual truth**.
3. **Aya visual-routing parity (`E31` + `E23` on Aya):** Extract decoder visual-token states, attention mass, and swapped-image sensitivity on Aya `SCREEN` so all three models have complete representation-to-behavior parity.
4. **Rescuing Lost Visual Grounding (`E36` + Inference-Time Visual-Routing Intervention):**
   - **`E36` (`T59`/`T60`, [prelim.md](prelim.md#e36-retrieval-augmented-demonstrations-and-predicted-category-guidance-in-fixed-id-reporting-g7--ongoing-branch)):** Compare zero-shot joint reporting against `FIT`-only visual nearest-neighbor demos (`T59`), random-demo formatting controls, and `T60` predicted-category guidance (plus error-inheritance audit).
   - **Training-free visual-routing intervention:** Test whether attention-head reweighting / boosting caption-to-visual attention or injecting mean-pooled / visual-token category directions at inference time reduces `E35` joint-reporting drops and `E38` contradictory-cue flips—especially in Indic contexts.
5. **Generalization & Non-Leaky Validation:**
   - Replicate core behavioral + routing drop on **one parallel-caption or non-text-leaky visual benchmark** (e.g., translated COCO / xGQA / visual attribute or count check where caption TF-IDF alone fails) and lock a final held-out `CONFIRM` evaluation once `SCREEN` interventions are frozen.

---

## Direction 4: Better Alignment, Worse Transfer — The Geometry–Function Paradox

### Core Hook
Standard cross-lingual and cross-view alignment methods (Orthogonal Procrustes, CORAL covariance whitening, marginal feature rescaling) assume that reducing whole-representation distance aligns task-discriminative directions. Across your experiments, **better whole-feature alignment actively degrades functional transfer**, because hidden states are dominated by high-variance language-identity and token-position nuisance subspaces orthogonal to or misaligned with the task direction.

### Existing Evidence to Club
- **`E12` Procrustes vs. Ridge ([phase3.md](phase3.md#what-the-experiments-establish)):** On 2,160 paired `FIT` image anchors in PCA-64, Orthogonal Procrustes **improved feature reconstruction MSE over centered identity while *worsening* probe transfer**; unconstrained Ridge beat Procrustes by `+0.0256` (Qwen) and `+0.0582` (Gemma) AUROC.
- **`E41` PCA-CORAL failure ([phase3.md](phase3.md#what-the-experiments-establish)):** Full-covariance `PCA-CORAL` whitening *reduced* midpoint `caption_mean` AUROC by `−0.0266` (Qwen) and `−0.0109` (Gemma).
- **`E30` + `P1-C` + `P3` asymmetric swap & rescaling failure ([synthesis.md](synthesis.md#2-show-what-changes-the-interpretation)):** Switching `Last → Mean` boosted a `Last`-trained probe by `+6.42 to +9.51` AUROC points, whereas switching `Mean → Last` collapsed a `Mean`-trained probe by `−12.46 to −17.15` points—and `P1-C` view-specific feature rescaling recovered only `2–7%` (`+0.26` to `+1.15` pts).

### Novel Testable Hypothesis: The Nuisance-Subspace Mechanism
Decompose $h_{\text{last}} = h_{\text{mean}} + \delta$:
1. `Last`-token states contain high-variance positional/EOS/token-specific nuisance variance ($\delta$) that `Mean` pooling averages out.
2. Fitting $w_{\text{last}}$ on `Last` forces weights to suppress $\delta$ (rough orthogonality to $\delta$); evaluating $w_{\text{last}}$ on `Mean` preserves signal while removing $\delta$ → **AUROC jumps**.
3. Fitting $w_{\text{mean}}$ on `Mean` never exposes the probe to $\delta$, leaving $w_{\text{mean}}$ unconstrained along $\delta$'s high-variance subspace; evaluating $w_{\text{mean}}$ on `Last` injects massive projection variance $\text{Var}(\delta \cdot w_{\text{mean}})$ → **AUROC collapses** (and diagonal feature rescaling cannot fix a misaligned direction).
4. Analogously across languages, Procrustes and CORAL align high-variance language/style axes rather than the low-variance category subspace.

### New Experiments Needed (Almost Entirely CPU)
1. **Nuisance-subspace decomposition & intervention:** Compute SVD/PCs of $\delta = h_{\text{last}} - h_{\text{mean}}$ on `FIT`, measure $\text{Var}(\delta \cdot w_{\text{mean}})$ vs. $\text{Var}(\delta \cdot w_{\text{last}})$ and cosine alignment of $w_{\text{last}}$ vs. $w_{\text{mean}}$, and **project out the top-$k$ PCs of $\delta$** (plus test a pooling-invariance regularizer) when evaluating $w_{\text{mean}}$ on `Last`.
2. **`E10` Geometry vs. function ([prelim.md](prelim.md#e10-geometric-agreement-versus-actual-transfer)):** Compare signed probe cosine and linear CKA against actual `E01` transfer across depths and poolings.
3. **`E13` Category-score imitation vs. full-feature matching ([prelim.md](prelim.md#e13-category-score-imitation-versus-full-feature-matching)):** Train a target student to match out-of-fold source category probabilities (`T18`/`T55`) vs. `E12` Procrustes/Ridge feature maps.
4. **`E22` Category-anchor alignment ([prelim.md](prelim.md#e22-category-anchor-alignment-versus-image-context-alignment)):** Fit orthogonal maps on present-minus-absent category prototypes rather than whole-image pairs.

### Fast CPU Go/No-Go Test & Decision Rule
- **Test (Zero GPU on Qwen & Gemma):** (1) Project out top-$k$ PCs of $\delta = h_{\text{last}} - h_{\text{mean}}$ on cached `SCREEN` features and score frozen $w_{\text{mean}}$ on `Last`; (2) run `E13` (category-score imitation) vs. `E12` Procrustes/Ridge and `E10` cosine/CKA diagnostics.
- **Go:** Projecting out top-$k$ nuisance PCs recovers **≥50% (+6–8+ AUROC pts)** of the `Mean → Last` collapse (far beating the 2–7% rescaling baseline), AND/OR `E13` / `E22` beats whole-feature Procrustes while showing MSE-vs-transfer dissociation.
- **Kill:** Projecting out $\delta$ PCs recovers `<2–3` pts (same dead-end as diagonal rescaling) and `E13`/`E22` add nothing beyond `E12`.

---

## Direction 5: Stable Benchmarks Hide Unstable Decisions — Micro-Level Turnover & Consistency-Regularized Readouts

### Core Hook
Cross-lingual benchmarks look robustly solved on aggregate metrics: swapping alternate human captions barely moves AUROC (`E07`: `<0.009` shift), and `caption_mean` pooling shrinks the average transfer gap to `1.6–3.0` AUROC points (`E29`). Yet underneath those smooth averages, **20–27% of individual image-category decisions flip across languages**, and `caption_mean` actually **explodes** excess cross-language turnover (`B − W`) by `+12.63` points in Qwen and `+3.32` points in Gemma (`E46`).

### Existing Evidence to Club
- **`E07` aggregate stability ([phase2.md](phase2.md#2-per-model-quantitative-summary-primary-14-category-macro-95-paired-bootstrap-ci)):** Alternate captions produced near-zero aggregate AUROC shift (`+0.0009` to `+0.0086` across draws 1–2).
- **`E46` turnover explosion ([phase3.md](phase3.md#e46-results-review--21-november-2026)):** Switching `last_caption → caption_mean` slashed within-language alternate-caption disagreement `W` (`28.80% → 12.96%` Qwen; `22.97% → 15.09%` Gemma) while barely touching between-language disagreement `B` (`30.51% → 27.29%` Qwen; `24.55% → 19.99%` Gemma), widening `B − W` from `+1.71% → +14.34%` (Qwen) and `+1.58% → +4.90%` (Gemma).
- **`E25` shared-error structure ([phase1.md](phase1.md#e19e25--confidence-and-shared-errors)):** High cross-context disagreement (`23.5%` Qwen, `18.3%` Gemma) coexisted with significant common-error excess over independence (`22–24/24` strata above permutation null).

### New Experiments Needed
1. **Post-`E46` cross-head turnover concordance ([directions.md](directions.md#new-direction-after-e46--do-different-source-language-readouts-identify-the-same-context-sensitive-images)):** Measure whether the two non-target source heads flip on the *same* images in the same direction (above marginal independence), testing whether context sensitivity is an intrinsic image property or predictive multiplicity of the probe.
2. **Novel method — Cross-caption consistency training ([directions.md](directions.md#can-agreement-across-captions-of-the-same-source-image-improve-transfer-to-an-unseen-caption-language)):** Using leave-one-language-out 3-source training on `FIT` (`caption_mean`), add an explicit penalty on logit differences across the same image's three source captions, benchmarked against both standard 3-source pooling (`E32`) and a **same-label different-image** control, evaluating AUROC, error, and turnover `B` on the **held-out 4th language**.
3. **Behavioral turnover check (GPU):** Measure `W` and `B` decision flips on **actual VLM generated outputs** (`E35`) across alternate captions and languages (available if `E35` is extended to `E07` changed draws).

### Fast CPU Go/No-Go Test & Decision Rule
- **Test (Zero GPU on Qwen & Gemma):** Run (1) post-`E46` cross-head turnover concordance on saved `E46` predictions, and (2) the **3-source consistency-regularized linear probe** on cached `FIT`/`DEV-S`/`SCREEN` `caption_mean` features vs. standard 3-source pooling and the same-label different-image control.
- **Go:** Consistency training reduces held-out 4th-language turnover `B` **while improving or preserving AUROC/accuracy** relative to both standard 3-source pooling and the same-label different-image control (and/or post-`E46` concordance reveals striking probe-dependent multiplicity).
- **Kill:** Consistency training only reduces flips by flattening/under-predicting logits (hurting AUROC) or fails to beat the different-image label-matched control.

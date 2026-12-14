# G9–Q6 preliminary experiment catalog

The cards describe the tests, comparisons and interpretation criteria. See [the shared protocol and source index](P1.md#preliminary-experiment-reference) and the historical [Phase 1](phase1.md), [Phase 2](phase2.md) and [Phase 3](phase3.md) records for execution and results.

## 3. G0: automatic validity gate — not counted as an experiment

**Phase 1 status:** passed and unflagged (p = 0.362).

- Verify unique canonical image IDs, exact image/caption/label joins, raw original-language field provenance, duplicate captions, missing files and the actual common four-language population. Use lossless integer/hex conversion; large IDs must not pass through lossy floating-point parsing.
- Check label alphabet, unknown masks, all split/image overlaps and category supports. Verify that labels, category indices and target language metadata do not enter the representation input through filenames, prompt construction or preprocessing.
- Check processor/token-span alignment, deterministic repeated features, feature shapes and attention visibility. A visual prefix with no access to later text should not acquire unexplained language differences; a model with a different visibility pattern must be documented rather than forced into that expectation.
- Fit prior/constant references and three fixed within-partition whole-vector label permutations, shared across languages and carrying masks with their vectors. This is an image-level random-target control adapted from M1, not the original word-type selectivity test. Under imbalance, high accuracy can be trivial; inspect discrimination against its appropriate null and fitting/evaluation behavior.
- If a control suggests identity leakage, label leakage, wrong token extraction, one-class fitting or an optimizer failure, stop substantive interpretation and repair the automatic pipeline. No image review or new human semantic judgments are a repair step.

## 5. Detailed strict-initial cards

All prerequisites below mean reusable data, features or fits. They do not require E01-E04 to show a gap. Every initial card admits strong, weak, null or insufficiently resolved outcomes.

### 5.1 Phase 1

The six families below were executed for both checkpoints, with E03's shallow reference shared across them. See [the Phase 1 results review](phase1.md#phase-1-results-review--19-november-2026) for evidence and interpretation limits.

#### E01. Within-context accessibility and the complete transfer grid

**Phase:** initial. **Status:** completed in Phase 1. **Provenance:** original initial test. **Role:** Anchor.

**Required inputs:** G0. Shared validity and selection guards always apply.

**When to use:** Entry experiment after G0 passes.

**Question:** Does a source-language head fail on another caption context even when that target context supports a useful category readout?

**Concrete comparison:** For each model and fixed decoder depth, fit one multilabel linear readout per language on the same FIT images. Apply every fitted readout unchanged to all four languages' SCREEN features: four matched-context cells and twelve transfer cells. Use the identical category IDs, cohort and default caption draw.

**Readouts:** Per-category and supported-category macro AUROC/AP; Brier/NLL; fixed-threshold outcomes. Plot complete grids and depth profiles. For a route s→t, compare D(t,t) and D(s,t) on exactly the same target images and report both absolute values.

**Fitting / supervision boundary:** Source-only regularization/layer selection uses that source's DEV-S. Target-trained heads are explicitly supervised comparators, not knowledge oracles. No target refitting of the transferred head.

**What the result can decide:** A stable transfer deficit with useful target-context decoding motivates compatibility-related branches. Weak diagonal and transferred scores motivate estimation/capacity/context checks. Strong transfer can still motivate confidence or category-specific questions.

**Interpretation limit:** A diagonal-minus-transfer gap does not uniquely identify coordinates or absent information. A target-trained head can be worse than a source head. Native caption content is not controlled; this reference measurement is not itself a novel contribution.

**Method lineage:** S01, S31, S39, T27. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E02. Image, caption and combined information sources

**Phase:** initial. **Status:** completed in Phase 1. **Provenance:** original initial test. **Role:** Diagnostic contrast.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** Initial reference block; do not wait for a large language gap.

**Question:** How much category predictability is already available without the image, and does adding the image change accessibility or transfer?

**Concrete comparison:** Compare frozen VLM features from image-plus-original-caption and caption-only inputs at the same caption-defined readout position. Add a single image-only reference using encoder/projector features; any decoder image-only carrier text is fixed and has no four-language interpretation. Fit separate, matched-capacity heads for each feature source.

**Readouts:** Absolute discrimination and proper scores, combined-minus-caption-only paired differences, and source-target grid changes. Keep architecture stages separate.

**Fitting / supervision boundary:** All heads and scaling are fitted on FIT; source-only selection uses DEV-S. Image identity determines all partitions. A stage that never attends to trailing caption tokens is not four language-specific observations.

**What the result can decide:** Strong caption-only predictability makes text/context explanations worth retaining. Reproducible combined-input gains motivate image-related analysis. Similar visual-only scores with different combined-context scores locate an observational contrast to investigate.

**Interpretation limit:** Removing a modality changes the input distribution; combined-minus-text performance is not a causal decomposition. Label predictability from text is not a caption-mention annotation. No new captions, blank synthetic images or semantic judgments are needed.

**Method lineage:** S24, S47, S16, S25, T21. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E03. Shallow caption predictability reference

**Phase:** initial. **Status:** completed in Phase 1. **Provenance:** original initial test. **Role:** Diagnostic contrast.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** Initial reference block; complements E02 rather than replacing it.

**Question:** Are category decisions or apparent language differences predictable from simple surface features of the released captions?

**Concrete comparison:** Fit a word/character TF-IDF linear classifier and a length-only classifier against image-presence labels, using untouched native captions. Fit a pooled character-feature classifier as a separately named multilingual baseline; do not equate separate vocabularies' dimensions for direct coefficient comparison.

**Readouts:** Held-out within-context discrimination/proper scores and differences from caption-only neural readouts. Report whether strong category patterns recur in both shallow and neural features.

**Fitting / supervision boundary:** Vocabularies, IDF weights, length normalization and classifiers use FIT only. The paired image population and caption draw match E01. No translated vocabulary or category-name mapping is constructed.

**What the result can decide:** A shallow baseline matching a proposed deep effect motivates a stronger lexical/context account. Deep improvement beyond these baselines can justify retaining representation-level analysis, subject to image-source checks.

**Interpretation limit:** Correlated words can predict unmentioned categories through scene associations. This experiment does not identify true native mentions, linguistic understanding or pretraining memorization. Language-specific baseline accuracy is not an intrinsic ranking of languages.

**Method lineage:** S02, S15, S16, T11. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E04. Readout position and pooling sensitivity

**Phase:** initial. **Status:** completed in Phase 1. **Provenance:** original initial test. **Role:** Diagnostic contrast.

Phase 1 compared last-caption and caption-mean pooling. The optional post-caption and decoder visual-token pooling arms were unavailable.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** Initial extraction block; use only positions exposed reliably by the checkpoint.

**Question:** Is an apparent accessibility/transfer gap stable across positions, or specific to a narrow readout location?

**Concrete comparison:** At the same fixed depths compare the last caption token, mean caption-token state and a fixed common post-caption end-of-turn/assistant-boundary position. Separately inspect decoder visual-token pooling where available. Document which tokens can attend to which modalities and positions under the actual attention mask.

**Readouts:** Same-context and transferred discrimination/proper-score profiles at each site; compare the complete prespecified route grid, whether or not E01 contains a gap.

**Fitting / supervision boundary:** Independent heads have matched capacity and FIT/DEV-S support. Do not select a site from SCREEN peaks. Pool caption tokens separately from image and role tokens; otherwise sequence length changes mixture weights.

**What the result can decide:** A site-specific gap motivates information-distribution or measurement-route follow-ups. A persistent gap across sites motivates broader compatibility analysis. A language difference in an ostensibly identical prefix state triggers an extraction audit.

**Interpretation limit:** Many causal decoders' image-prefix states cannot see later captions; inspect the architecture rather than assuming language conditioning. Better pooled decoding does not prove that the model routes or uses that information during answering.

**Method lineage:** S05, S47, S24, S29, T40. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E19. Unadapted source confidence as a selective decision policy

**Phase:** initial. **Status:** completed in Phase 1. **Provenance:** revised existing card. **Role:** Decision-use analysis.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** Initial G9 reference after source heads exist; no calibration result, transfer deficit or E17 run is required.

**Question:** Does unadapted source confidence identify reliable target-context category decisions, beyond aggregate category ranking?

**Concrete comparison:** Freeze each E01 source head at the fixed midpoint depth and its 0.5 decisions. For each category, obtain source-DEV-C quantile cutoffs on raw correctness confidence c=max(p,1-p) targeting 50%, 75% and 90% coverage. Apply those identical cutoffs to each target context, with deterministic include-ties handling and actual source/target coverage reported. All policies retain the same underlying binary classifier. Target risk/coverage curves are descriptive evaluations, never a source of policy cutoffs. Recalibrated policies belong only to a later E17 extension.

**Readouts:** Actual coverage and retained error rate; P(retained | y=1), retained-positive sensitivity and overall P(retained and d=1 | y=1); corresponding negative-case results; macro category summaries and prior/always-absent references. Include a score-blind retention reference at matched actual coverage, whose expected risk is the unselected base error rate. Show category AUROC/AP, base error and error prevalence alongside selective results.

**Fitting / supervision boundary:** Cutoffs use only source DEV-C confidence values; no target labels, target score quantiles or target calibrator select them. Decisions are never re-fitted for an easier retained set. All four diagonal-context and twelve cross-context policies are reported; unsupported error subgroups remain unresolved.

**What the result can decide:** Useful discrimination with weak error triage can open a G9 reliability direction immediately. Stable confidence triage can support a portability question even when aggregate scores look similar. Low risk obtained mainly by retaining absent-category cases limits the practical claim.

**Interpretation limit:** This studies diagnostic-head decisions, not natural-language abstention or VLM self-awareness. Coverage changes the population. Positive-temperature-only scaling preserves each category's confidence ordering and 0.5 decisions, so it is not a new ranking method; later calibration comparisons must not imply otherwise.

**Method lineage:** S33, S47, T27. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E25. Image-level agreement of cross-context errors

**Phase:** initial. **Status:** completed in Phase 1. **Provenance:** new initial test. **Role:** Paired outcome analysis; reuses predictions.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** Initial paired analysis of E01 scores at the fixed midpoint; no aggregate gap, calibration failure or selected hard-example list is needed.

**Question:** Do caption contexts fail on the same images, or can similar aggregate scores conceal different error sets?

**Concrete comparison:** For each fixed source head, compare its four context-conditioned 0.5 decisions on identical SCREEN image-category cells. For all six unordered language pairs report decision disagreement and common-wrong events. Separately compare the four diagonal heads, clearly labeling that this also changes the fitted head. Define e_t=1[d_t!=y]; within y=0 and y=1 compare observed common-error frequency with the product of marginal error frequencies. A fixed label-stratified permutation of one context's error indicators provides an image-association null while preserving both error prevalences.

**Readouts:** Per-category base errors, disagreement, P(e_s=1,e_t=1 | y), excess over the conditional-independence reference, and P(e_t=1 | e_s=1,y) when its denominator is supported. Use 1,000 fixed-seed within-label permutations and paired image bootstrap intervals. Show constant/prior references and positive/negative strata; high agreement from both predicting absence is not recognition success.

**Fitting / supervision boundary:** No new head, selected direction or semantic correctness judgments are fitted. The fixed source head ensures that the main contrast changes context rather than classifier. Diagonal comparisons are secondary. Masks and common cells match E01. Sparse error-conditionals are reported as unresolved with counts, not zero or evidence of independence.

**What the result can decide:** Shared difficult images can open a common-difficulty question; excess disagreement can open a context-specific accessibility/reliability question even with similar averages. The analysis does not need one language to perform worse and does not select a preferred language or ensemble.

**Interpretation limit:** Error agreement cannot establish the underlying cause. Image difficulty, independent caption content and annotation noise all remain possible. This is a distinct scientific analysis of reused predictions, not an extra independent VLM run or an oracle context-selection experiment.

**Method lineage:** S33, S39, S16, T27. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

### 5.2 Remaining initial designs

#### E05. Accessibility under different probe capacities

**Phase:** initial. **Provenance:** revised existing card. **Role:** Diagnostic contrast.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** Initial capacity reference after G0; no weak linear result or language gap is required.

**Question:** How dependent are within-context accessibility and portability on the diagnostic readout family?

**Concrete comparison:** At the fixed midpoint depth ceil(L/2), compare a linear head with independent per-category one-hidden-layer MLPs. For the primary capacity comparison both receive the same 64-dimensional source-FIT PCA features (clipped to valid rank), the same source scaler, and the same known cells. Also retain E01's full-feature linear reference so PCA-induced loss is visible. Transfer each whole source system unchanged; target-context comparators are fitted on target FIT at this identical depth.

**Readouts:** Within-context and transferred AUROC/AP and proper scores; train/evaluation gaps, parameter counts and fitting variation. Apply the same automatic shuffled-label controls to both families. Show reduced-linear versus full-linear results before attributing any change to nonlinearity.

**Fitting / supervision boundary:** Freeze the fitting recipe before scores: linear C grid from the shared protocol; MLP widths {16,64}, L2 coefficients {0.001,0.1} on mean loss, ReLU activation, Adam learning rate 0.001, maximum 200 epochs, and earliest minimum-DEV-S-log-loss checkpoint, with fixed seeds {0,1,2}. Select width/L2 by source DEV-S macro AUROC averaged across seeds; report all seeds, not a winning seed. The MLP grid has four configurations, but more parameters and checkpoint selection than the linear family; these are explicit differences. Each category has its own nonlinear head, avoiding an unannounced category-sharing change. No VLM weights are updated.

**What the result can decide:** A nonlinear gain can open a readout-family-dependent accessibility direction; similar estimates can support using the simpler family. A large PCA penalty or unstable nonlinear fitting leaves the comparison unresolved. No outcome is assumed in order to run this initial contrast.

**Interpretation limit:** Capacity families have unequal parameterization and optimization; a finite comparison does not establish the best possible decoder. Nonlinear success does not show causal use by the VLM, and failure does not prove information absence. Later E06 can address finite-sample estimation if it becomes consequential.

**Method lineage:** S01, S44, S02, S10, S16. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E14. Shared, context-offset and context-specific category heads

**Phase:** initial. **Provenance:** revised existing card. **Role:** Discovery contrast.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** Initial common-rule reference; the shared image targets justify the comparison before any transfer result.

**Question:** How much category information supports a shared decision rule across the four observed contexts?

**Concrete comparison:** Compare a pooled shared linear head, jointly fitted shared slopes with language-specific intercepts, and separate language heads at the fixed midpoint depth. Every FIT image contributes total weight one across its four views in pooled fits. Include a frozen-shared-slope intercept-only control to distinguish changing an offset from refitting slopes. Add the four fixed leave-one-language-out shared heads as source-only pooled-context comparators; do not search source subsets.

**Readouts:** Per-context discrimination and Brier/NLL, parameter counts and FIT-to-SCREEN differences. An intercept change at fixed slopes cannot change within-category AUROC/AP; joint refitting can. Keep those two comparisons separate. Separate target-seen pooled fits from leave-one-language-out transfer.

**Fitting / supervision boundary:** Seen-context pooled models choose C on the equal-language DEV-S macro objective; a leave-one-language-out model uses only its three included languages for all fitting/selection. Intercept-only controls hold pooled slopes fixed and fit offsets on FIT. Separate heads follow their source-only DEV-S protocol. These target-seen models are supervised diagnostics, not zero-shot systems; image weighting and loss/regularization normalization remain explicit.

**What the result can decide:** Shared success can open a common-rule direction; useful context-specific slopes can open a context-dependent readout question. Fixed-slope offsets changing only probability quality can open a score-scale question. Weak or unstable fits remain informative about this reference family, without assuming a pre-existing gap.

**Interpretation limit:** Extra parameters and heterogeneous caption content can account for differences. A shared fitted head does not prove a shared causal representation. This is not an independent source-portfolio study or reactivation of Q11.

**Method lineage:** S39, S34, S44, T23, T47. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E24. Modality order at a readout that sees both inputs

**Phase:** initial. **Provenance:** new initial test. **Role:** Diagnostic input contrast.

**Required inputs:** E01, E04. Shared validity and selection guards always apply.

**When to use:** Initial extraction comparison if the checkpoint genuinely supports both native serializations. Technical support, not an E01-E04 outcome, determines availability.

**Question:** Are accessibility and portability sensitive to where the image occurs relative to the unchanged native caption?

**Concrete comparison:** For exactly the same image-caption pair, compare image-then-caption with caption-then-image inside the same user turn. In both arms read the identical native terminal boundary AFTER BOTH modalities, at all four fixed depths. Fit own-order heads and transfer them unchanged across order within each language; show within-order four-language transfer grids separately. Keep image pixels/crops, caption bytes and all other template tokens identical except the necessary modality placement. The last caption token is NOT a valid common site for the caption-first arm of a causal model.

**Readouts:** Own-order accessibility, same-language cross-order portability, cross-context grids at each order, and proper scores. Report actual processed token order, spans, attention visibility and any unavoidable sequence-position differences. Compare with E04's fixed-input site contrast rather than combining the two into a single winner.

**Fitting / supervision boundary:** Each order uses the same FIT image IDs and matched linear-head recipe; source-order preprocessing/head stay frozen on cross-order application. Select only on the appropriate source-order DEV-S. G0 must verify that the processor preserved the requested order and the terminal state can see both inputs. If a model rewrites both orders identically or cannot serialize an order, report unavailable/no distinct manipulation; do not force it using activation edits.

**What the result can decide:** Order-sensitive accessibility or portability opens a concrete input-layout/measurement direction. Stability narrows that particular concern. Both outcomes are interpretable before knowing whether language transfer succeeds.

**Interpretation limit:** Order changes positions and attention opportunities together; this is not a pure causal test of language or one attention mechanism. A syntactically valid reordered input can be atypical of training. The contrast establishes operational robustness, not information loss or task use.

**Method lineage:** S05, S06, S24, S47, T40. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E26. Same-input portability across decoder depths

**Phase:** initial. **Provenance:** new initial test. **Role:** Readout portability reference.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** Initial structural reference wherever the four decoder-depth features share a coordinate dimension and consistent residual-stream hook. No language gap is required.

**Question:** How unusual is cross-context readout incompatibility compared with moving a readout across depth while keeping the entire input unchanged?

**Concrete comparison:** Within each language and model, take a head fitted at one fixed depth and apply its unchanged scaler/head to each adjacent depth's features for the exact same image-caption input and site. Use both directions for all adjacent pairs (six directed routes when four depths exist). Compare with an independently fitted head at the receiving depth and with E01's same-depth cross-language routes. Do not fit a cross-depth map or expand into every layer-language combination.

**Readouts:** Receiving-depth own-fit versus transferred AUROC/AP, Brier/NLL, thresholded outcomes and raw feature/logit scale shifts; full route profiles. Report useful absolute own-depth signal before interpreting a transfer penalty.

**Fitting / supervision boundary:** Only source-depth FIT fits and source-depth DEV-S selection define the transferred system; receiving-depth labels are not used to repair it. Use the same block-output residual-stream interface at all depths, without silently mixing final-normalized and unnormalized states. If dimensions/hooks differ, mark unsupported rather than invent a bridge. The own-receiving-depth head remains a supervised comparator.

**What the result can decide:** Same-input cross-depth failure can show that operational incompatibility is not unique to changing a caption language. Stability across depth with context-sensitive transfer can motivate a more specific contrast. Either result refines which portability phenomena deserve later explanation.

**Interpretation limit:** Depth also changes processing, feature scale and coordinates; this is an operational reference, not a nuisance-matched causal control for language. It cannot assign a language gap to rotation, information absence or an abstract processing stage. E01 already varies the training depth; this card uniquely tests a head at a DIFFERENT receiving depth.

**Method lineage:** S01, S29, S31, S33, T40. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E27. Existing-caption diversity in readout training

**Phase:** initial. **Provenance:** new initial test. **Role:** Training-view comparison.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** Initial comparison once released native-caption multiplicity is checked automatically. No caption-sensitivity result from E07 is required.

**Question:** Does exposure to more of each training image's existing caption contexts improve within-context accessibility or portability without adding independent images?

**Concrete comparison:** At the fixed midpoint depth within each source language, compare training on canonical draw-0 caption features against training on every distinct released native caption of the same FIT images. Give image i total loss weight one: each of its m_i captions receives weight 1/m_i. Hold the canonical source-FIT scaler fixed across arms and preserve the total image-weight/L2 convention. Evaluate each fitted system separately on fixed held-out caption draws 0, 1 and 2; do not average test predictions into an ensemble. Repeat existing caption rows with split weights as an uncounted objective-equivalence check, not a third treatment.

**Readouts:** Per-draw within-context and cross-context AUROC/AP and proper scores, image-paired gains, caption counts/duplicate rates and fitting stability. Display absolute canonical-arm performance. Report variation across evaluation draws separately from image bootstrap uncertainty.

**Fitting / supervision boundary:** Image partitions and independent training-image count are identical. Both arms use the same four-value C grid and the same canonical source DEV-S selection objective; richer-view fitting does not get a larger tuning budget. Source-only preprocessing and trained heads remain fixed at transfer. All four languages are sources and targets. If only one distinct caption exists for an image, that image contributes the same single view in both arms.

**What the result can decide:** Consistent gains can open a training-context coverage direction; source-only gains can open a context-specialization question. No gain can justify retaining the simpler readout protocol. None assumes that canonical-caption transfer first failed.

**Interpretation limit:** Additional captions add observations of the same images, not independent visual support or verified sentence equivalence. Content diversity and wording cannot be separated using these records alone. Unlike E07, which changes which single captions train and test the reference analysis together, this card changes TRAINING-view diversity while holding each evaluation draw fixed.

**Method lineage:** S02, S11, S15, S44, T45, T47, T49. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E28. Category co-occurrence support shift at readout fitting

**Phase:** initial. **Provenance:** new initial test. **Role:** Matched training-support stress test.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** Initial label-defined generalization question. Pairs and support rules are selected before model outputs; no E01 gap or E09 heterogeneity result is required.

**Question:** Can a diagnostic category head generalize to a released category combination absent from its own fitting positives, and does that behavior differ by caption context?

**Concrete comparison:** For a target root A and context root B, train a binary A head in two matched arms at the fixed midpoint. The withheld-combination arm uses m FIT positives from A=1,B=0; the mixed-support control uses m/2 positives from that cell and m/2 from A=1,B=1. Its familiar m/2 positives are the same core images used in the withheld arm. Both use the exact same m FIT negatives with A=0, so independent image count and A prevalence match. Let m=2*floor(min(n_FIT(10),n_FIT(11))/2). Fit both arms for each source language and apply each whole system unchanged to all four SCREEN caption contexts. Use common SCREEN A=0 negatives to evaluate A=1,B=0 and A=1,B=1 positives separately. Report both arm differences within each positive stratum and their difference, rather than only a pooled winning score. Use three fixed hash-ranked FIT allocations {0,1,2}, sharing each allocation's image lists across languages and arms where applicable.

**Readouts:** Primary within-stratum AUROC and paired arm differences, each absolute baseline, AP with actual stratum prevalence, positive sensitivity/negative specificity, and training-allocation variation. This deliberately balanced training task does not supply naturally calibrated presence probabilities; its raw Brier/NLL is not G9 calibration evidence.

**Fitting / supervision boundary:** Freeze a common scaler using withheld-arm FIT inputs only and apply it to both arms, avoiding hidden exposure to A=1,B=1 positives through preprocessing. Use the shared C grid selected only on source DEV-S familiar positives A=1,B=0 and A=0 negatives; unfamiliar positive combinations never select a head. The same deterministic image masks are used for En/Hi/Bn/Te. All support masks come from the released category CSV. A pair is eligible only if m>=60, enough FIT negatives exist, DEV-S has >=10 familiar positives and >=10 negatives, and SCREEN has >=20 positives in EACH stratum plus >=40 common negatives. The label-only rule ranks eligible pairs by descending minimum SCREEN positive-stratum count, lexical ties, then takes the first three distinct target roots. It accesses no model scores and no CONFIRM features or outputs.

**What the result can decide:** A co-occurrence-sensitive loss of generalization can open a precise readout-support/context question. Stable generalization can narrow concerns about these particular category associations. Differences across native caption contexts motivate follow-up without assuming a pure language effect or requiring object-mention gold.

**Interpretation limit:** Only the diagnostic head lacks the held-out positive combination; the frozen VLM may have seen it in pretraining. The fixed positive-image budget trades familiar-combination examples for new-combination examples, so it cannot isolate exposure from per-cell sample allocation. Both scene distribution and caption content can change with co-occurrence. This does not certify a spurious shortcut, compositional reasoning, object counts or relations. E09 only stratifies an unchanged training distribution; this card changes training support with an explicit matched control. All three category pairs remain one family.

**Method lineage:** S02, S16, S30, S44, T27, T42. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

### 5.3 E28 automatic label-only eligibility check

The pinned-CSV audit found 72 ordered eligible pairs under E28's fixed support rule. It selected the following three distinct target roots using only category counts, with no model outcomes. `10` means A present/B absent and `11` means both present. Each table row is a case inside E28, not another experiment. Unknown A/B cells are excluded from that pair's cohorts; the selected image lists must be identical across languages.

| Target A | Context B | m positives per training arm | FIT 10 / 11 | DEV-S 10 | SCREEN 10 / 11 | SCREEN common A=0 negatives |
|---|---|---:|---|---:|---|---:|
| plant.n.02 | building.n.01 | 548 | 548 / 561 | 41 | 91 / 91 | 177 |
| building.n.01 | person.n.01 | 420 | 420 / 464 | 43 | 76 / 71 | 213 |
| body_part.n.01 | plant.n.02 | 464 | 524 / 464 | 37 | 78 / 68 | 213 |

These counts establish only design eligibility, not power, effect size or generalization. If G0 finds missing released images/captions and changes the common image population, recompute/version the label-only eligibility audit before any model results; do not silently reuse this table. No CONFIRM model input, feature or prediction has been used.

## 6. Detailed later-preliminary reserve

These cards retain their result-dependent activation conditions and must not be described as already executed initial tests. Their presence preserves methodological options, not a promise to pursue them all.

#### E06. Learning efficiency and independent-image support

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Discovery contrast.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** For stable above-prior categories; particularly before interpreting weak target-trained comparators.

**Question:** Is the apparent gap mainly associated with finite-sample readout estimation, or does it persist as training support increases?

**Concrete comparison:** Fit the same linear head on nested 25%, 50% and 100% subsets of FIT image IDs, shared across languages. Preserve the head family and the source's full-FIT-selected regularization for the primary curve; a separately labeled re-tuned curve can assess sensitivity if necessary.

**Readouts:** Within-context and transfer learning curves with actual positive/negative image counts, train/evaluation differences and uncertainty. Prequential codelength is an optional summary within this family, not an additional experiment.

**Fitting / supervision boundary:** Subsets are generated before scores are observed and every caption view stays with its image. Any optional online code respects image blocks, prefix-only fitting and an explicit prior code. The optional prequential code must not inherit a C chosen using the full FIT sequence: choose hyperparameters using only the current prefix and its internal image-group development split, or fix them externally before coding. A fixed-C learning curve and a valid prequential code are different protocols.

**What the result can decide:** Gaps shrinking with support motivate an estimation-limited direction or parking premature missing-information claims. Persistent differences at the available support justify more focused compatibility work, not extrapolation beyond the data.

**Interpretation limit:** A short curve cannot establish asymptotic performance or sufficient power. Rare categories may be unestimable at smaller subsets. Repeated captions cannot be counted as new independent visual examples.

**Method lineage:** S11, S12, S44, T11. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E07. Dependence on which existing caption is selected

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Discovery contrast.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** For any promising language or route pattern before promoting it as a research direction.

**Question:** Is the observed pattern robust to the released collection's existing caption variation?

**Concrete comparison:** Repeat the reference analysis under three prespecified deterministic draws of one original caption per image/language. Select independently within each language's released captions; caption index is not a translation alignment. Report duplicate selections for images with too few unique captions.

**Readouts:** Image-paired changes in language gaps, route rankings, category effects and calibration. Distinguish caption-draw variation from fitting-seed variation.

**Fitting / supervision boundary:** Keep image partitions, primary category cohort and model/preprocessing settings fixed. Refit source heads on the drawn FIT captions; selection remains within that source's development data.

**What the result can decide:** Stable effects remain candidate directions. Effects dominated by a particular caption draw motivate a context-selection/measurement question, or a narrower claim rather than blanket rejection.

**Interpretation limit:** The small released writer pool is not a population sample of a language community. Caption resampling does not create independent images or prove that meanings are matched. No caption is translated, repaired or manually checked.

**Method lineage:** S15, S29, S46, T45. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

**Phase 2 comparison.**

**Why now.** E01 showed directional gaps, and E03 established strong caption-only lexical signal. One original caption draw cannot establish stability to which description of the image was selected.

**Comparison.** Begin with the existing E07 question, using a cheaper frozen-head screen before its full refit. Audit the pinned original-caption inventory and preselect draws 1 and 2 through the established deterministic selector. Record exact repeated text and caption IDs. On supported same-image cohorts compare each draw to draw 0 with the same frozen source and receiving-context heads, separately at each pooling. Count how many views actually changed for every context. Report the paired draw change in the transfer contrast, both absolute diagonal/transfer changes, and the pooling interaction using only matched views. Include a matched draw-0 result for the subset with genuinely changed captions and any restricted macro. If distinct draws or category support are sparse, report the coverage limitation before launching model runs. Reuse draw-0 activations and any byte-identical inputs under the same verified execution policy.

**Decision.** Stable gaps across eligible views support pursuing a portability account. If the gap or ordering depends materially on the selected views, narrow the claim to the view or run the existing E07 refit extension with each draw's FIT and DEV-S counterparts. The frozen screen measures test-view sensitivity given heads trained on draw 0. The refit extension additionally changes the head's training view. An observed draw effect cannot distinguish wording from semantic content. [M2 T27 — explicitly separated settings](https://proceedings.mlr.press/v162/bugliarello22a.html).

#### E08. Length and surface-form sensitivity on unchanged captions

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Paired analysis.

**Required inputs:** E01, E03. Shared validity and selection guards always apply.

**When to use:** When a gap correlates with caption/token lengths or differs by pooling site.

**Question:** Does the pattern persist on automatically defined image subsets with comparable caption lengths, and after accounting for simple surface features?

**Concrete comparison:** Record character length, model-token length and Unicode-script composition from original text. Define pairwise common-image length-ratio bands from FIT, then report the existing frozen heads on the corresponding SCREEN strata. A nuisance-only error predictor is a separately fitted reference, not a semantic matching device.

**Readouts:** Gap stability across length bands, support/prevalence changes, and predictability of errors from the surface features alone. Use the same image subset for both members of a language comparison.

**Fitting / supervision boundary:** Band boundaries/nuisance models use FIT and DEV-S, not SCREEN performance. No truncation, transliteration, translation or newly written equivalent caption is introduced. If a nuisance-only model predicts classifier errors, its FIT error targets must come from image-group out-of-fold category decisions with fold-local preprocessing, not in-sample mistakes; evaluate it on the final frozen head's held-out decisions.

**What the result can decide:** Length-dependent patterns motivate a more specific input-processing or measurement direction. Persistence limits a simple length-only account but does not remove content confounds.

**Interpretation limit:** Matching length is not matching meaning, token difficulty or information content. Stratum selection changes the evaluated population. Observational script statistics cannot establish a causal script/tokenizer failure.

**Method lineage:** S15, S29, S46, T10, T16. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E09. Category co-occurrence and scene-load heterogeneity

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Paired analysis.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** When an aggregate effect could conceal a small category/scene subset.

**Question:** Are gaps widespread, or concentrated in particular category associations or images containing more annotated categories?

**Concrete comparison:** Use only the released binary vector to define category multiplicity and training-estimated co-occurrence. For supported categories, choose the strongest FIT co-occurring root by a fixed association rule, then stratify existing SCREEN outcomes by that root and by multiplicity bands.

**Readouts:** Per-category route gaps and proper scores within supported strata; compare the full result with leave-one-category-out macro summaries. Report all designated strata, not only the largest gap.

**Fitting / supervision boundary:** Association choices and multiplicity boundaries use FIT labels only. Test labels define evaluation strata but are never model input or cue guidance. Unknown cells do not count as absent categories.

**What the result can decide:** Concentrated effects motivate a specific category/context direction; broad effects support a more general question. Aggregate findings disappearing after removing one root require a narrower claim.

**Interpretation limit:** Category multiplicity is not object count, crowding, salience or spatial complexity. Co-occurrence can legitimately help recognition; correlation does not prove a shortcut. Unsupported strata stay unestimated.

**Method lineage:** S24, S16, S33, T27. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E10. Geometric agreement versus actual transfer

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Discovery contrast.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** After useful category signal is established; weak/unstable probes cannot support a strong geometry claim.

**Question:** Do similar category directions or representation geometries imply useful cross-context readout transfer in this setting?

**Concrete comparison:** Compute signed present-positive cosine between independently fitted category-head directions in the common raw basis, and linear CKA on image-aligned SCREEN context rows. Add FIT split-half direction stability as a reference. Compare these quantities with E01 transfer scores and gaps.

**Readouts:** Full category/route scatterplots and paired uncertainty for geometry-versus-function relationships; show absolute diagonal discrimination. Do not select examples from a best-looking plot.

**Fitting / supervision boundary:** Undo feature standardization in coefficients before comparing directions. Directions are fitted without SCREEN labels; CKA uses paired image IDs, not assumed sentence equivalence. Do not compare raw Qwen and Gemma coordinate vectors.

**What the result can decide:** High geometric agreement with poor useful transfer motivates measurement/decision-specific explanations. Apparent disagreement below within-context estimator stability motivates better estimation first.

**Interpretation limit:** This can characterize dissociation, not prove shared semantic computation or causal use. Geometry/transfer dissociation already exists in the literature; a dataset-specific observation alone needs further contribution checking.

**Method lineage:** S39, S17, S46, T40. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E11. Mean and scale adjustment before unchanged-head transfer

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Discovery contrast.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** When a useful source/target signal coexists with a transfer deficit or score shift.

**Question:** How much of the operational transfer deficit is sensitive to simple input-distribution statistics?

**Concrete comparison:** For each route compare unchanged source preprocessing, mean-shift correction h_t−mu_t+mu_s, and diagonal mean/scale correction mu_s+sigma_s*(h_t−mu_t)/sigma_t. Apply the same source-fitted head/scaler after each raw-space map; protect zero-variance coordinates with a fixed numerical floor.

**Readouts:** Changes in category AUROC/AP, Brier/NLL, thresholded outcomes and logit distributions. Report all three variants together.

**Fitting / supervision boundary:** mu/sigma use corresponding source/target FIT inputs only, with equal weight per image. No target labels are used to fit the corrections; target-input access makes this input-informed adaptation, not unchanged-source transfer.

**What the result can decide:** Large consistent gains motivate an offset/scale-sensitive compatibility direction. Calibration-only gains motivate the confidence branch. No gain parks these particular corrections, not all coordinate accounts.

**Interpretation limit:** Context means may reflect different caption content or pooling, not a pure language component. Scaling can change useful information and margins; correction success is not a unique causal explanation.

**Method lineage:** T14, T04, T06, S39, S33. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

**Phase 2 comparison.**

When E29 leaves a supported residual at caption-mean midpoint, test E11 on that fixed representation and all directed routes. Use paired image populations on FIT to estimate source/target feature means and scales from training inputs. Keep the unchanged head and source scaler in every arm. Compare the identity, mean shift and mean-plus-diagonal-scale variants, with a fixed scale floor and the unchanged target-fit diagonal as an accessibility reference. A mean shift is a constant logit offset for a linear head with a fixed affine scaler, so its within-category ranking should stay invariant. Treat that as a control. Separate proper-loss changes from ranking changes under diagonal rescaling, and label both maps as target-input-informed. Material discriminative recovery supports a narrow covariate-scale account. Loss-only recovery belongs with E17's probability story. A precise lack of benefit weakens these simple transformations in this setting and provides a cleaner prerequisite for deciding whether E12 is warranted. [M2 T04 — normalization and mapping constraints](https://aclanthology.org/D16-1250/).

#### E12. Image-anchored constrained versus flexible feature maps

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Conditional extension.

**Required inputs:** E01, E11. Shared validity and selection guards always apply.

**When to use:** Only if there is useful absolute signal and a stable unresolved transfer deficit.

**Question:** Can a map estimated from existing same-image contexts improve portability, and does its constraint matter?

**Concrete comparison:** At a source-DEV-S-selected depth, fit a source-FIT PCA basis with r=min(64, source rank). In that shared reduced basis compare identity/centering-only transfer, a target-to-source orthogonal Procrustes map and a regularized unconstrained linear map, using FIT image pairs. Fit the source category head in that same basis for every map.

**Readouts:** Held-out category transfer and proper scores alongside paired feature-reconstruction error. Report map rank/support and whether gains extend beyond reconstruction.

**Fitting / supervision boundary:** Select ridge strength using paired DEV-S reconstruction without target semantic labels; fixed r avoids target test selection. Map fitting is paired-image adaptation. Full-space reference scores are separate from reduced-space comparisons.

**What the result can decide:** Constraint-sensitive functional improvement motivates a precise mapping question. Better reconstruction without useful transfer limits feature-matching accounts. Unstable maps motivate rank/sample analysis rather than a missing-information conclusion.

**Interpretation limit:** Image pairing is weak semantic correspondence; captions may differ legitimately. A flexible fitted map can learn context structure rather than merely rotate coordinates. No patching or base-model updates occur.

**Method lineage:** T02, T04, T14, S34, S44. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E13. Category-score imitation versus full-feature matching

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Conditional extension.

**Required inputs:** E01, E12. Shared validity and selection guards always apply.

**When to use:** When feature-map results raise the question of what information alignment should preserve.

**Question:** Does transferring a category-defined decision target behave differently from matching a source context's entire feature representation?

**Concrete comparison:** Keep each source head fixed. On paired FIT images train a target-context linear student to imitate its 25 source category probabilities, then compare with the hard-label target head from E01 and the image-anchored feature-map route from E12. Use the same reduced input dimension for matched comparisons where applicable.

**Readouts:** True-label AUROC/AP and proper scores, teacher agreement, and teacher/student error agreement. Agreement is never substituted for category correctness.

**Fitting / supervision boundary:** Use out-of-fold source teacher scores on FIT image groups so soft targets do not contain the teacher's in-sample memorization. No new captions or translations are generated. Select student regularization on declared development data and label that supervision.

**What the result can decide:** Divergent true-label outcomes motivate a task-sufficient-versus-whole-feature alignment direction. Teacher agreement without correctness gain motivates a reference-bias concern or parking that imitation method.

**Interpretation limit:** This is a new readout-level adaptation of distillation, not a reproduction of sentence distillation. Source scores can be wrong or miscalibrated; no preserved native meaning or universal English reference is established.

**Method lineage:** T18, T55, T47, S33, S34. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E15. Source-only PCA bottlenecks and transfer retention

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Discovery contrast.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** When high-dimensional estimation or source-specific features remain plausible concerns.

**Question:** Do dimensions useful for source-context prediction help or hurt transfer as representation bandwidth increases?

**Concrete comparison:** Fit source-FIT PCA once; compare linear heads on the first 16, 64 and 256 components, clipped to valid rank, plus the full feature reference. Regularization uses source DEV-S only. Apply each fitted system unchanged to target SCREEN features.

**Readouts:** Source and transfer discrimination/proper-score retention relative to full features, explained variance and fitting stability. Keep all dimensionality results rather than a target-selected winner.

**Fitting / supervision boundary:** No target-guided component subset or semantic interpretation is used. A language-specific PCA basis remains part of that source system, including when applied to another context.

**What the result can decide:** Source gains accompanied by transfer deterioration motivate a specificity/estimation direction. Parallel improvements motivate insufficient bandwidth. Unstable low-rank results do not establish an intrinsically low-dimensional shared concept.

**Interpretation limit:** High variance is not semantic relevance. Projection onto the existing head's own weight span cannot change that unchanged head's scores and is not proposed as a separate improvement experiment. No LLM-judged component selection is required.

**Method lineage:** S30, S17, S44, T04. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E17. Source-only versus target-context probability recalibration

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Discovery contrast.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** When discrimination and proper-score/decision outcomes do not move together.

**Question:** Can a probability-scale adjustment account for poor reliability while leaving category ranking unchanged?

**Concrete comparison:** For a frozen head compare raw logits, positive-temperature scaling, and positive-temperature-plus-intercept scaling. Fit each global calibration form on source DEV-C, then separately fit the target-DEV-C comparator. Use supported categories with equal category contribution and natural within-category prevalence.

**Readouts:** Brier/NLL, reliability curves, ECE as descriptive support, and fixed-threshold outcomes. Keep per-category AUROC/AP as invariant checks for the monotone transforms.

**Fitting / supervision boundary:** The base head/depth were selected independently using FIT/DEV-S. Target calibration uses existing labels but is target-supervised adaptation. Neither calibration form is selected using SCREEN performance.

**What the result can decide:** Substantial proper-score improvement with preserved ranking motivates a calibration-sensitive direction. Residual ranking deficits require another account. Source calibration failing where target calibration helps motivates a portability question about probability scales.

**Interpretation limit:** Positive temperature/intercept transforms cannot fix per-category ranking; temperature alone cannot change a 0.5 decision. Calibrated scores do not prove accessible information is used by the VLM. Global calibration may hide category-specific residuals.

**Method lineage:** S33, S39, T14, T19. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

**Phase 2 comparison.**

**Why now.** E01 showed a mismatch between ranking and proper losses. E19's selective-risk support limits leave the reliability question unresolved. A no-GPU probability diagnostic has higher decision value than immediately fitting a correctness head.

**Comparison.** Use the combined last-caption midpoint logits for both checkpoints and the raw-versus-calibrated arms in E17. Keep one selected source head per source context. For each model, reuse the four source DEV-C diagonal score routes and compute the 12 missing source-on-target DEV-C routes once from verified cached target features. The target calibrator must see the **same frozen source head scored on that target's DEV-C inputs**. A target-trained head's diagonal is a separate reference. Fit positive temperature and positive temperature plus intercept under the same fixed category weights and objective on source DEV-C and separately on target DEV-C. Evaluate all arms on common SCREEN cells. Compare paired Brier and log-loss improvements against raw scores and the fixed FIT-prior reference. Verify per-category AUROC/AP invariance up to ties and numerical tolerance, and report 0.5 decision changes separately. Keep the original E19 cutoffs and claims scoped to their raw policy.

**Decision.** If source calibration improves proper losses on supported routes, retain a portable probability correction as a direction. If only target calibration improves them, retain probability-scale transfer under target supervision as the narrower direction. If improvements are small with informative intervals, park these calibrator forms in this setting. Ranking gaps require separate evidence either way. [M1 S33 — decision confidence](https://arxiv.org/abs/2605.31220), [Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html).

#### E18. Conditional reliability beyond aggregate calibration

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Paired analysis.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** When aggregate calibration appears good or masks category-specific behavior.

**Question:** Can an apparently reliable aggregate score coexist with concentrated errors or miscalibration in specific released-data groups?

**Concrete comparison:** Reuse frozen E01 scores and optionally E17 calibrators. Evaluate per-category reliability and automatically defined caption-length/category-multiplicity strata, using boundaries fixed from FIT. Include constant-prior and always-absent decision references.

**Readouts:** Per-category Brier/NLL, positive/negative error rates and reliability summaries; show both macro and micro aggregates and actual group support. Do not equate low error on negatives with successful positive-category recognition.

**Fitting / supervision boundary:** No new model or semantic labels are needed. The primary group list is fixed before SCREEN inspection; later interesting groups are labeled exploratory and cannot replace the full report.

**What the result can decide:** Hidden group failures motivate a conditional-reliability direction. Uniform stability makes a group-specific narrative less promising at this resolution. Unsupported groups remain unresolved rather than counted as passing.

**Interpretation limit:** Sparse bins and correlated category bits limit precision. These groups do not label object salience, culture or semantic caption content. Aggregate reliability cannot be converted into an individual-image guarantee.

**Method lineage:** S33, S39, S15, T27. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E20. Learned correctness readouts versus margin-based confidence

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Conditional extension.

**Required inputs:** E01, E17. Shared validity and selection guards always apply.

**When to use:** Only for categories with enough correct and incorrect out-of-fold decisions to estimate a second target.

**Question:** Do frozen representations contain transferable decision-correctness information beyond the category head's own confidence?

**Concrete comparison:** Generate source-FIT out-of-fold category decisions using image-group cross-fitting; label each decision correct/incorrect from the existing CSV. Fit a regularized correctness head from the same pre-answer features and compare with a margin-only head and c=max(p,1−p). Apply the systems to held-out target decisions from the final source classifier.

**Readouts:** Correctness AUROC/AP, proper scores and selective error/coverage, with error prevalence and absolute base classification performance. Show cross-fitted source behavior alongside target transfer.

**Fitting / supervision boundary:** Correctness labels never come from in-sample predictions of their underlying classifier. Keep all tuning within FIT/DEV-S and calibration within DEV-C. Cross-fit versus full-fit decision-distribution differences must be reported.

**What the result can decide:** A stable extra correctness signal motivates a confidence-readout branch. No gain favors simpler confidence measurement or leaves the issue unresolved if errors are scarce.

**Interpretation limit:** The second head can learn category associations or error patterns; it is not evidence of VLM metacognition. This adapts correctness probing to diagnostic classifier decisions, not the source papers' free-text answer correctness. If error counts are insufficient, mark the correctness target unestimable; never manufacture errors or obtain manual labels to enable the study.

**Method lineage:** S33, S47, S16, T18. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E21. Source-trained layer mixtures versus a selected single layer

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Conditional extension.

**Required inputs:** E01, E16. Shared validity and selection guards always apply.

**When to use:** When source accessibility, transfer or reliability peak at different fixed depths.

**Question:** Is useful information distributed across depths in a way a simple source-trained mixture can retain?

**Concrete comparison:** Fit a softmax-weighted mixture over the fixed same-dimensional decoder depths plus a linear category head, using source FIT only. Compare with the source-DEV-S-selected single-layer head and an equal-weight mixture. Use predeclared per-layer scaling from source FIT; do not add encoder/projector vectors of incompatible dimension.

**Readouts:** Within-context/transfer discrimination and proper scores, mixture weights and stability. If extending to correctness mixtures, use E20's derived out-of-fold labels and report it within this family.

**Fitting / supervision boundary:** Regularization and stopping use source DEV-S. Target-specific mixture weights are a different supervised comparator, not the main transfer system. Extra mixture parameters and training flexibility must be explicit.

**What the result can decide:** Consistent source-trained gains motivate a distributed-accessibility direction. Source-only gains without transfer benefit motivate depth-specific source specialization. Unstable learned weights favor the simpler reference or further preliminary checks.

**Interpretation limit:** Mixture success does not identify a causal processing stage; layer coordinates/scales can be incompatible. Learned weights from one context are not universal language-neutral components.

**Method lineage:** S33, S31, S44, T40. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E22. Category-anchor alignment versus image-context alignment

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Conditional extension.

**Required inputs:** E01, E12. Shared validity and selection guards always apply.

**When to use:** When independent-caption feature matching is ambiguous and sufficiently supported categories exist.

**Question:** Does constraining alignment to the shared category target behave differently from matching complete same-image caption contexts?

**Concrete comparison:** Using FIT labels, compute source/target present-minus-absent feature means for the primary categories. Fit an orthogonal target-to-source map from those category-direction anchors in a common source PCA basis with r=min(16, primary-category count−1, source rank), which is at most 13 under the audited cohort. Refit the identity, image-anchored and direct target-supervised comparators at this same r; do not compare only against E12’s larger basis.

**Readouts:** Held-out category discrimination/proper scores, direction-anchor stability and reconstruction versus transfer. Include a category-identity-permuted training-anchor null as a fitting control, never as semantic truth.

**Fitting / supervision boundary:** This uses target FIT labels and is explicitly target-supervised diagnostic adaptation. Prototype support, dimension and regularization are fixed from training/development data; all SCREEN labels remain scoring-only.

**What the result can decide:** A stable contrast with full-context alignment motivates target-granularity as a research direction. Similarity to a direct supervised head may show that the map simply learned the category task. Unstable prototypes leave the direction unresolved.

**Interpretation limit:** Co-occurring categories affect prototypes, which are not isolated concept vectors. Sparse anchors underdetermine maps; supervised alignment cannot prove pre-existing language-independent coordinates or solve missing sentence equivalence.

**Method lineage:** S20, S34, S17, T18, T47, T49. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

#### E23. Image sensitivity with the caption held fixed

**Phase:** later. **Provenance:** retained later-preliminary candidate. **Role:** Conditional input contrast.

**Required inputs:** E01, E02. Shared validity and selection guards always apply.

**When to use:** When a promising result still leaves the contribution of the image unclear.

**Question:** Do category scores respond to changing the image when the actual caption text is unchanged?

**Concrete comparison:** Freeze a source-trained head. For each supported category, automatically pair distinct SCREEN images with opposite known category labels, using a rule fixed from label/metadata before reading model scores. For each original caption language of the anchor image, compare h(I_anchor,c_anchor) with h(I_partner,c_anchor), retaining the real labels of the image actually shown. Reuse the same image pairs across languages.

**Readouts:** Signed score change toward the positive image, decision changes and relation to the original E01 gap. Report unpaired leftover images, category/multiplicity imbalance and image-pair uncertainty. Pairings from different categories can share images; do not pool their pairs as independent replicates. Keep primary uncertainty category-wise, or use a valid joint dependency-cluster procedure if an aggregate is later needed.

**Fitting / supervision boundary:** No new image is generated or edited. Caption text is copied unchanged; original category annotations supply all outcome labels. All members stay in SCREEN and never enter fitting; pair allocation is disjoint for the primary category analysis.

**What the result can decide:** Consistent image-sensitive scores support investigating input-image dependence. Weak sensitivity despite useful caption-only prediction motivates a context-dominance account or measurement refinement.

**Interpretation limit:** The moved caption can be off-distribution. It is not a verified false or misleading caption: its original image label does not tell us what it mentions. Many image properties change, so a response cannot be attributed uniquely to the chosen category or a pure language effect.

**Method lineage:** S16, S25, S24, S06, T49. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

## 7. E16: uncounted selection and reporting guard

#### E16. Dependence on the layer-selection rule

**Phase:** guard. **Provenance:** uncounted reporting guard. **Role:** Uncounted selection/reporting guard.

**Required inputs:** E01. Shared validity and selection guards always apply.

**When to use:** Always accompany any selected-depth summary; this is a reporting guard, not an independent initial or later experiment.

**Question:** Does the conclusion depend on choosing a layer with information from the target context?

**Concrete comparison:** Using E01's fixed depth grid, compare a prespecified midpoint, source-DEV-S-selected depth, and target-DEV-S-selected depth for each unchanged source head. Also show the full unselected profiles. The last choice is explicitly target-supervised selection.

**Readouts:** Differences in transfer gap, category discrimination and confidence reliability under the three declared policies. Report selection variability across the existing caption draws when available.

**Fitting / supervision boundary:** Depth choice never uses SCREEN or CONFIRM labels. The same per-source heads and target SCREEN cohort are reused, so this is an analysis of selection, not another independent model family.

**What the result can decide:** A selection-dependent result must carry the corresponding supervision claim. This audit can identify a pipeline/reporting issue but is not counted as a separate research direction or extra experiment.

**Interpretation limit:** A target-development-selected peak is not an upper bound on all knowledge and is not zero-shot selection. This audit prevents an interpretive artifact; it is not a novel contribution merely because performance changes.

**Method lineage:** S31, S46, T27, S29. See the [primary-source index](P1.md#primary-source-index-and-provenance) and the corresponding M1/M2 cards. These are bounded methodological adaptations, not necessarily the source paper's original task or evidence that our proposed comparison is novel.

## 12. Phase 2 pooling contrasts

#### E29. Does mean pooling reduce the paired transfer gap?

**Why now.** E04 showed general score gains. Phase 1's midpoint AUROC gap estimates changed from 0.110 to 0.030 in Qwen and 0.062 to 0.016 in Gemma. Those were differences of reported point estimates, with no uncertainty for the change in the gap. This new contrast asks whether transferred scores improve relative to their own receiving-context diagonals. It is more specific than another E04 score table.

**Comparison.** For each source s, target t and pooling p, define G(p) = AUROC(t→t, p) − AUROC(s→t, p) on identical target cells. Estimate G(last-caption) − G(caption-mean) within every bootstrap draw. Use the equally weighted 12-route mean per model at the midpoint with image-plus-caption as the primary contrast. Show each route, the residual mean-pooling gap, both absolute arms and the receiving diagonal gain. Repeat the contrast for caption-only as a diagnostic, and present AP plus paired proper-loss results separately. Use the same E01/E04 prediction identities and fit histories in every comparison.

**Decision.** A supported reduction with a useful target diagonal justifies treating pooling as a contributor and testing E30. A remaining consequential gap leaves readout incompatibility open and admits E11. A similar reduction under caption-only weakens an account that requires image input. Imprecise reduction or residual estimates leave the corresponding question open. Independent fits at each pooling are part of this estimand. [M1 S05 — pooled and final-position probes](https://arxiv.org/abs/2606.01679), [M2 T40 — separating transfer and prediction](https://arxiv.org/abs/2101.11109).

#### E30. Does a fixed head benefit from different pooling?

When E29 establishes consequential gap reduction, cross the two cached feature poolings with the two corresponding source heads at the combined midpoint. Apply each whole head, including its original scaler, unchanged to last-caption and caption-mean features in the same residual-stream basis. Reuse E01/E04's matched cells. Score the two crossed arms on the exact target rows and assert feature width, hook, checkpoint and input provenance before using either. Use separate source and receiving-context heads in each arm to report both the matched transfer gap and the absolute outcomes. Compute the effect of switching features for each fixed head, and their paired interaction. Retain the original training and regularization identities. The interaction compares two fitted systems and can include their fit differences. Gains for a fixed head support a feature-view contribution without refitting. Gains requiring a matching pooled head support a head–pooling dependency. Crossed-head failure in both directions may reflect an off-distribution feature swap, which limits the mechanism claim. [M1 S05 — readout location](https://arxiv.org/abs/2606.01679), [M2 T40 — separating representations and predictors](https://arxiv.org/abs/2101.11109).

## 13. Post-Phase-1 and post-Phase-2 candidate preliminary experiments (E31–E45)

Added 20 November 2026 from a systematic pass over [M1.md](M1.md), [M2.md](M2.md) and [research.md](research.md), evaluating the [Phase 1 results review](phase1.md#phase-1-results-review--19-november-2026) and the [Phase 2 results review](phase2.md#phase-2-results-review--decision-register--20-november-2026) **individually** and **without restricting candidates to reusing Phase 1 artifacts**. All 15 additions (`E31–E45`) are non-overlapping with `E01–E30`, preserve the shared image-ID partitions (`FIT` / `DEV-S` / `DEV-C` / `SCREEN`; **`CONFIRM` stays closed**), require zero new human annotation, translation, native lexical checking or base-model weight updates, and remain candidate preliminary proposals rather than completed runs or novelty claims.

### 13.1 Candidates motivated by the Phase 1 review (evaluated independently of Phase 2)

The Phase 1 review established: (a) strong within-context accessibility (`0.894–0.909` midpoint diagonals; `0.942–0.947` visual-only encoder/projector) alongside universal off-diagonal transfer penalties (`48/48` unfavorable per model); (b) marked directional asymmetry (`En→Indic` gaps exceeded every reverse `Indic→En` route at midpoint, with `Hi→En` smallest in both models); (c) strong shallow caption-only predictability (`char TF-IDF` `0.850–0.883`, beating Qwen caption-only in `3/4` contexts); (d) divergence between ranking and proper loss at final depth (narrower AUROC gap `0.110→0.080` Qwen / `0.062→0.042` Gemma alongside worse log-loss penalty `0.382→0.437` / `0.231→0.365`); and (e) unexamined structured reporting (`G7`) despite `0.90–0.947` internal accessibility.

#### E31. Decoder visual-token accessibility and caption-to-visual attention routing

**Origin:** Phase 1 review. **Question link:** G9–Q6. **Compute mode:** Fresh GPU extraction (decoder visual-token spans + attention summaries; does not require Phase 1 feature reuse).

**Triggered by:** Phase 1 `E02` showed image-only encoder/projector AUROC (`0.947/0.942` Qwen, `0.945/0.942` Gemma) outperformed every combined-input midpoint decoder diagonal (`0.894–0.909`), while decoder visual-token pooling was unavailable in Phase 1 and Gemma's midpoint image gain over caption-only was only `+0.012`.

**Question:** Does visual category information degrade inside the decoder's visual-token stream itself, or does it remain intact on decoder visual tokens while failing to route into caption readout positions across languages?

**Concrete comparison:** For both checkpoints and all four languages (`en/hi/bn/te`) at fixed depths `ceil(L/4), ceil(L/2), ceil(3L/4), L`, extract **decoder visual-token mean states** (pooled strictly over the verified image-token span inside each decoder block) alongside caption-span states, and record layer-wise attention mass from `last_caption` and `caption_mean` tokens onto visual tokens versus caption/role tokens. Fit matched linear category heads on decoder visual-token states (both within-context and cross-context transfer) and pair them against encoder/projector (`E02`) and caption-span (`E01`/`E04`) accessibility.

**Readouts:** Layer-wise visual-token diagonal and transfer AUROC/AP/Brier/NLL, visual-token-minus-caption-token paired accessibility gap, and per-language/per-depth caption-to-visual attention mass paired with `E01` route gaps.

**Fitting / supervision boundary:** Standard FIT/DEV-S/SCREEN partitions (`CONFIRM` closed); `eager` attention mode on batch 1 with verified non-overlapping image/caption/role token masks; no attention editing or intervention.

**What the result can decide:** High decoder visual-token AUROC (`~0.94`) paired with lower caption-token AUROC and language-varying visual attention localizes a multimodal routing bottleneck (`S05`/`S47`); dropping decoder visual-token AUROC across depth points instead to visual-stream attenuation (`S49`).

**Interpretation limit:** Attention weights are observational diagnostics, not causal proof of information routing (`S05`, `M1 §4`). Causal attention masks prevent visual prefix tokens from attending to trailing captions in purely causal layers, so visual-token differences across languages can only emerge where bidirectional/cross-attention exists (document actual visibility per checkpoint).

**Method lineage:** S05, S47, S24, S49, T31.

#### E32. Leave-one-language-out multi-source transfer and source-consensus directions

**Origin:** Phase 1 review. **Question link:** G9–Q6 (`Q11` source-portfolio aspect). **Compute mode:** New CPU multi-source fits (reusable cached features or fresh sites).

**Triggered by:** Phase 1 `E01` showed systematic directional asymmetry (`En→Bn` `0.197` Qwen, `En→Hi` `0.131` Gemma; all three `En→Indic` gaps exceeded their reverse `Indic→En` routes, while `Hi→En` was smallest at `0.040`/`0.020`). Existing `E14` pools all four languages (target-supervised), leaving true zero-shot multi-source transfer untested.

**Question:** Does combining the three non-target languages strictly without target access eliminate the single-source transfer asymmetry observed in Phase 1?

**Concrete comparison:** For each held-out target language `t ∈ {en, hi, bn, te}`, use ONLY the three source languages `s ≠ t` on `FIT`/`DEV-S` to compare: (a) each individual source head `s → t` (`E01`), (b) a **leave-one-language-out (LOLO) 3-source pooled linear head** (each `FIT` image receives total loss weight `1`, i.e., `1/3` per source view), (c) an equal-weight logit ensemble of the 3 source heads, and (d) `S39`'s **source-only SVD consensus direction** (top right singular vector of the 3 unstandardized source category directions in the common raw basis, with scalar slope/intercept fitted only on the 3 sources' `FIT`/`DEV-S`). Contrast `T23`-style source-`DEV-S` single-source selection against a target-`DEV-S` oracle selector (explicitly labeled target-supervised).

**Readouts:** Target-context `AUROC`/`AP`/`Brier`/`NLL` and paired gap reductions vs mean single-source and best source-`DEV-S`-selected single source, separately for `last_caption` and `caption_mean` at midpoint (and final layer).

**Fitting / supervision boundary:** Strictly zero target `t` inputs or labels enter fitting, scaling, SVD consensus, or `C` selection for arms (a)–(d) (`source_only_transfer`); equal total per-image FIT weight preserved.

**What the result can decide:** Substantial LOLO/SVD gains over single-source transfer show that Phase 1's large `En→Indic` deficits reflect single-source overfitting rather than inaccessible target geometry; persistent deficits even under 3-source pooling confirm a target-specific incompatibility.

**Interpretation limit:** Three non-target languages are not a balanced typological sample; improvements from 3-source pooling conflate language diversity with caption-content diversity across 3 independent descriptions of each FIT image (`T23`, `T27`).

**Method lineage:** S39, T23, T27, T38, S40.

#### E33. Auxiliary language-identity decodability and category–language subspace entanglement

**Origin:** Phase 1 review. **Question link:** G9–Q6. **Compute mode:** New CPU language-ID fits and post-extraction linear projections.

**Triggered by:** Phase 1 `E01` gaps peaked early (`L/4`: `0.217` Qwen) and shrank toward final depth (`L`: `0.080` Qwen, `0.042` Gemma), while `E03` showed strong script/lexical signal (`char TF-IDF` `0.850–0.883`).

**Question:** How strongly is caption-language identity linearly entangled with category-head directions across depth and pooling, and does projecting out the FIT-estimated language-ID subspace alter transfer?

**Concrete comparison:** Using existing caption-language metadata (`en/hi/bn/te`), fit a 4-way multinomial L2 linear language-ID probe on `FIT` (selected on `DEV-S`) at every fixed depth (`L/4, L/2, 3L/4, L`) and both poolings (`last_caption`, `caption_mean`) under `image_caption` and `caption_only`. Measure: (1) held-out `SCREEN` language-ID accuracy and NLL; (2) principal angles (`S17`) and fraction of category-direction norm lying inside the 3-dimensional language-ID subspace; and (3) an observational post-extraction projection control (`P_null = I - U_lang U_lang^T` fitted on paired 4-language `FIT` features — labeled `target_fit_input_adapted` — before refitting or evaluating category heads, compared against an equal-rank random-subspace projection).

**Readouts:** Depth/pooling curves of language-ID separability, category-to-language subspace overlap, and paired transfer-gap change after language-subspace projection vs random-rank-3 projection.

**Fitting / supervision boundary:** Purely post-extraction diagnostic linear projection on frozen features; zero base-model erasure, steering or weight edits (`M1 §2`). Estimating `U_lang` across all four languages uses target-language `FIT` inputs (not target category labels) and must be labeled `target_fit_input_adapted`.

**What the result can decide:** High early-layer / `last_caption` entanglement that drops under `caption_mean` or late layers — especially if rank-3 null projection narrows transfer gaps — links portability failures to linear language-ID interference; near-orthogonality or null projection leaving gaps unchanged rules out a simple shared language-subspace interference account.

**Interpretation limit:** Language identity in XM3600 bundles script, tokenization, length, and annotator content; removing a linear language-ID subspace does not prove a causal language-mixing mechanism (`S29`, `S45`).

**Method lineage:** S29, S45, S17, S46.

#### E34. Output-vocabulary logit-vector probing versus residual-stream probing

**Origin:** Phase 1 review. **Question link:** G9–Q6. **Compute mode:** Fresh GPU extraction (full output-vocabulary logits / affine lens; does not reuse Phase 1 hidden-state-only caches).

**Triggered by:** Phase 1 `E01` found that moving from midpoint to final depth narrowed the mean AUROC gap (`0.110→0.080` Qwen, `0.062→0.042` Gemma) while simultaneously **worsening** the mean log-loss penalty (`0.382→0.437` Qwen, `0.231→0.365` Gemma), and `S29`/`T22` warn that unembedding/output-vocabulary spaces behave differently from internal residual states.

**Question:** Does probing the model's output-vocabulary logit distribution (`S23`) — or intermediate states mapped through a FIT-trained affine lens (`S19`/`S07`) — exhibit different portability and probability-calibration behavior than residual-stream probing?

**Concrete comparison:** At the caption boundary (and post-caption generation boundary where valid), extract the full next-token vocabulary logit vector `z_vocab` (plus log-softmax probabilities) on `FIT`/`DEV-S`/`DEV-C`/`SCREEN` for `image_caption` and `caption_only`. Fit matched-capacity linear category readouts on `z_vocab` (compressed via source-FIT top-`r` PCA matching the residual-stream dimension or `r=256` alongside full regularized linear where feasible) and compare directly against matched residual-stream probes at midpoint and final depth. Optionally compare layer-wise unembedding projection vs a FIT-trained affine translator (`S19`/`S07`) from midpoint to final vocabulary logits.

**Readouts:** Within-context and cross-context `AUROC`/`AP`/`Brier`/`NLL` and transfer gaps for vocabulary-logit probes vs residual-stream probes, paired on identical 360 `SCREEN` images.

**Fitting / supervision boundary:** `S23` learned classifier over the full logit distribution — never single-token native category-name probabilities (excluded because native verbalizers are unverified and unequally tokenized, `M1 S23`). Any affine lens trained on target-language states is explicitly labeled target-input-adapted.

**What the result can decide:** If vocabulary-logit probes reproduce or amplify the final-layer NLL blow-up while preserving AUROC, the calibration divergence tracks the unembedding interface (`T22`/`S29`); if logit-space transfer exceeds residual-stream transfer, the unembedding projection acts as a cross-lingual bottleneck/normalizer.

**Interpretation limit:** Vocabulary-space recoverability does not verify native-language word meaning or free-caption factuality (`S29`).

**Method lineage:** S23, S29, S07, S19, T22.

#### E35. Individual versus joint structured category-ID reporting against frozen accessibility *(G7 — Ongoing branch)*

**Origin:** Phase 1 review + `research.md` Ongoing **G7**. **Question link:** **G7** (paired with Phase 1 `E01`/`E02`). **Compute mode:** Fresh GPU generation & constrained log-odds scoring (independent of Phase 1 feature reuse).

**Triggered by:** Phase 1 established strong internal category accessibility across all four languages (`0.894–0.909` midpoint diagonals; `0.942–0.947` visual-only), directly enabling `research.md`'s Ongoing **G7**: testing whether structured category reporting degrades even when internal category information is accessible.

**Question:** Can joint multilabel reporting over the fixed released category-ID space become unreliable across native-caption contexts while single-category queries and frozen internal probes remain accurate?

**Concrete comparison:** On the 360 `SCREEN` images with each of the four original caption contexts (`en/hi/bn/te`) plus an image-only control, prompt each frozen VLM using one fixed explicit category-ID interface (no native category-name translation) in two modes: (1) **individual binary query** (one category ID per forward for each of the 14 primary categories, recording both parsed binary decision and constrained Yes/No first-token log-odds), and (2) **joint multilabel report** (output the complete set of present category IDs from the 14 primary roots in a fixed JSON/CSV format, plus category-multiplicity stratification). Pair both modes against Phase 1's frozen midpoint/final diagonal probes (`E01`) and visual-only probes (`E02`).

**Readouts:** Format-compliance rate (kept strictly separate from semantic error, `M1 §8`), per-category F1/sensitivity/specificity, constrained-logit AUROC/Brier/NLL (individual mode), exact-set accuracy and per-image Hamming/F1 stratified by true category multiplicity (joint mode), and paired probe-minus-reporter gaps.

**Fitting / supervision boundary:** Zero fine-tuning, zero new human annotation, zero silent dropping of unparseable outputs; known-cell mask preserved (`6a20677eee04fd08` excluded from exact-set denominator and logged).

**What the result can decide:** High probe and individual-query accuracy paired with declining joint-report recall/precision as category multiplicity grows establishes an accessibility-versus-joint-reporting discrepancy (`G7`); high format failure or uniform failure across modes localizes an interface/instruction bottleneck instead.

**Interpretation limit:** Uses a shared formal category-ID interface; does not measure native Indic instruction comprehension, natural caption enumeration, or physical object counting (`research.md` G7, `M1 §8`).

**Method lineage:** S24, S04, S32, S05, T15.

#### E36. Retrieval-augmented demonstrations and predicted-category guidance in fixed-ID reporting *(G7 — Ongoing branch)*

**Origin:** Phase 1 review + `research.md` Ongoing **G7** & M2 core pack. **Question link:** **G7** (extension of `E35`). **Compute mode:** Fresh GPU generation with FIT-only retrieval bank.

**Triggered by:** Phase 1's strong visual-only (`0.945`) and combined (`0.90`) diagnostic readouts paired with `M2`'s core reporting-support cards (`T59`, `T60`).

**Question:** When fixed-ID joint category reporting fails (`E35`), do FIT-only retrieval demonstrations (`T59`) or predicted-category guidance (`T60`) improve reporting accuracy, or do they simply transfer an external predictor's errors?

**Concrete comparison:** Using a retrieval index built strictly from `FIT` images (excluding every `SCREEN` image and all of its language captions), compare `E35`'s zero-shot joint report against: (a) **T59-style retrieval-augmented few-shot demonstrations** (`k ∈ {2, 4}` nearest `FIT` images by frozen image-only encoder similarity, formatted with their released `FIT` category-ID vectors), (b) **random `FIT` demonstrations** (format-practice control isolating formatting from visual similarity), and (c) **T60-style predicted-category guidance** supplying the frozen `E01`/`E02` readout's predicted category IDs (strictly predicted, NEVER oracle query gold!) alongside a separate error-inheritance audit measuring how often the reporter copies a wrong predicted cue vs overrides it correctly.

**Readouts:** Format compliance, per-category F1, exact-set accuracy, paired gain over zero-shot and random-demo controls, and predictor-error inheritance rate (`M2 §7.3`).

**Fitting / supervision boundary:** Strict image-ID exclusion between `FIT` bank and `SCREEN` queries; added context and supervision budgets explicitly separated from original-input `E35` (`M2 §8.2`, `§8.5`).

**What the result can decide:** Random-demo gains isolate formatting bottlenecks; similarity-retrieval gains isolate visual/label context support; T60 guidance reveals whether the reporter can integrate an imperfect category cue or blindly echoes it.

**Interpretation limit:** Gains under retrieval or guidance alter the task input budget and do NOT establish that the base VLM previously lacked or suddenly recovered internal knowledge (`M2 §7.3`).

**Method lineage:** T59, T60, T42, S24, S33.

#### E37. Released caption-mention proxy versus shared image-presence targets in English and Hindi *(G2–Q2 — Standby branch)*

**Origin:** Phase 1 review + `research.md` Standby **G2–Q2**. **Question link:** **G2–Q2**. **Compute mode:** New CPU probe fits on released `xm3600_en.json` and `xm3600_hi.json` mention proxies (no GPU needed if reusing midpoint features, or fresh sites).

**Triggered by:** Phase 1 `E02`/`E03` showed native captions alone predict shared image presence strongly (`char TF-IDF` `0.850–0.883`, beating Qwen caption-only in `3/4` contexts), leaving open how much of the apparent `En↔Hi` accessibility and transfer gap reflects caption-mention salience versus visual image presence.

**Question:** How does replacing the shared image-presence target with the repository's released English/Hindi mention-proxy target change apparent within-context accessibility, modality gain (`image_caption` vs `caption_only`), and `En↔Hi` transfer?

**Concrete comparison:** Restricted strictly to **English and Hindi** (excluding Bengali and Telugu per the dataset authors' warning in `research.md`), aggregate the released `xm3600_en.json` and `xm3600_hi.json` synset records to the 25 shared roots via the repository's supplied hierarchy. Run the identical midpoint probing & transfer comparison (`image_caption`, `caption_only`, `image_only`, both `last_caption` and `caption_mean`) under two targets on the exact same `FIT`/`DEV-S`/`SCREEN` images: (a) shared image presence (`xm3600_annotation.csv`) and (b) released mention-proxy presence. Report support tables for both targets before fitting.

**Readouts:** Paired `AUROC`/`AP`/`Brier`/`NLL` differences between presence-targeted and mention-proxy-targeted readouts, `En↔Hi` transfer gap shifts, and `image_caption − caption_only` modality-gain shifts.

**Fitting / supervision boundary:** Pipeline-dependent released targets only; zero new human annotation, zero Bengali/Telugu mention files, zero claims about true human mention accuracy or model hallucination (`research.md` G2/Q2).

**What the result can decide:** Quantifies measurement sensitivity to target definition — specifically whether `caption_only` dominance and `En↔Hi` asymmetry sharpen under mention proxies while visual-only (`image_only`) performance drops, clarifying how much Phase 1's caption-conditioned signal reflects mention salience.

**Interpretation limit:** Released mention files are translation/extraction-pipeline proxies already filtered against image presence; they cannot certify true human assertions or cultural salience (`research.md` G2).

**Method lineage:** S16, S25, T45, `research.md` (G2, Q2).

#### E38. Contradictory structured category-ID cues versus preserved internal accessibility *(G14–Q12 — Standby branch)*

**Origin:** Phase 1 review + `research.md` Standby **G14–Q12**. **Question link:** **G14–Q12**. **Compute mode:** Fresh GPU forwards & structured generation under cue-conflict prompts.

**Triggered by:** Phase 1 established `0.945` visual-only and `0.90` combined internal category accessibility alongside `E25` shared-error structure, motivating a direct test of whether conflicting structured input cues override outputs while internal category signal persists.

**Question:** Under formal contradictory category-ID cues appended across English, Hindi, Bengali and Telugu caption contexts, do structured category answers flip toward the false cue while internal hidden states still linearly encode the true image category?

**Concrete comparison:** On `SCREEN` images with original captions (`en/hi/bn/te`), construct three deterministic formal cue conditions for each of the 14 primary categories (derived programmatically from the released CSV, zero translated prose): (1) `no_cue` neutral baseline, (2) `consistent_cue` (formal ID/value matching the released CSV bit), and (3) `contradictory_cue` (formal ID/value opposite to the released CSV bit). Measure (a) structured decision flip / cue-acceptance rate (`yes/no` constrained output), (b) frozen no-cue midpoint/final linear probe score evaluated on the cue-conditioned pre-answer state, and (c) a `FIT`-trained cue-invariant probe (trained across balanced consistent/contradictory `FIT` cues) to separate probe shift from loss of internal accessibility.

**Readouts:** Conditional cue-acceptance rate given correct `no_cue` baseline (`T62` pattern), format-compliance rate, and paired internal-probe AUROC under `contradictory_cue` vs `no_cue` across all four languages.

**Fitting / supervision boundary:** Formal category-ID/value cues only; zero misleading Indic prose, zero manual response judging; cue truth computed deterministically from `FIT`/`SCREEN` known cells (unknown cell excluded).

**What the result can decide:** High contradictory-cue override in generated outputs paired with intact internal probe AUROC (`~0.90`) demonstrates an output-vs-representation conflict across caption contexts (`G14–Q12`); collapsing internal probe scores instead shows cue contamination of the hidden state itself.

**Interpretation limit:** Measures structured formal-cue susceptibility, not natural-language hallucination or cultural counterfactual reasoning (`research.md` G14/Q12, `M2 T62`).

**Method lineage:** S06, S24, S32, T62.

---

### 13.2 Candidates motivated by the Phase 2 review (evaluated independently of Phase 1)

The Phase 2 review resolved all six directions with narrow intervals (`valid_draws = 2000/2000`, `0` parked, `0` unresolved), exposing five specific empirical mechanisms that each earned a `revise` qualification:
1. **Asymmetric pooling swap (`E29` + `E30`):** `caption_mean` reduced the midpoint AUROC gap by `+0.0798` (Qwen) / `+0.0460` (Gemma), and `last_caption` heads jumped **`+0.0919` / `+0.0512`** when fed `caption_mean` features **without refitting**, whereas `caption_mean` heads dropped **`−0.1293` / `−0.0884`** diagonal AUROC on `last_caption` features (interactions `+0.0865` / `+0.0453`) — while `caption_only` mirrored `80%` / `66%` of the pooling reduction (`+0.0640` / `+0.0304`).
2. **Complete ranking-vs-loss dissociation under FIT covariate scaling (`E11`):** `mean_scale` recovered essentially **zero** residual AUROC gap (`+0.0005` Qwen, `+0.0003` Gemma; `<1.7%` of `G_res`) yet delivered huge **label-free** proper-loss gains (`+0.2013` NLL / `+0.0429` Brier in Qwen; `+0.0662` NLL / `+0.0167` Brier in Gemma).
3. **Model-family calibration divergence & decision flips (`E17`):** `source_dev_c` calibration beat the FIT-prior reference in Gemma (`+0.0556` NLL) but stayed **worse than FIT-prior** in Qwen (`−0.1003` NLL), whereas `target_dev_c:temp_intercept` recovered `+0.2103` NLL in Qwen (beating FIT-prior by `+0.0702`, flipping `7.83%` of 0.5-decisions) and `+0.1274` NLL in Gemma (`3.77%` flips).
4. **Caption-draw coverage asymmetry & small Qwen draw-2 shift (`E07`):** Bengali (`bn`) had `0` alternate captions in `SCREEN` (`passed_restricted`), while `en/hi/te` gaps were nearly invariant in Gemma (`+0.0009` / `+0.0023` n.s.) and showed a small non-zero draw-2 shift in Qwen (`changed_9` `+0.0086 [+0.0014, +0.0153]`, pooling sign preserved).

#### E39. Within-caption token-position trajectory and terminal-token noise audit

**Origin:** Phase 2 review. **Question link:** G9–Q6. **Compute mode:** Fresh GPU extraction (sub-caption token slices; does not reuse Phase 1/2 two-pooling caches).

**Triggered by:** Phase 2 `E30`'s dramatic asymmetry — a fixed `last_caption` head gained `+0.0919` (Qwen) / `+0.0512` (Gemma) AUROC when evaluated on `caption_mean` features without refitting, while a `caption_mean` head collapsed (`−0.1293` / `−0.0884` diagonal AUROC) on `last_caption` features.

**Question:** Does Phase 2's pooling penalty originate specifically from terminal-token / punctuation / end-of-caption variance at the final caption token, or does it require averaging across the entire caption span?

**Concrete comparison:** On unchanged draw-0 captions (`image_caption` and `caption_only`) at midpoint (and final depth), extract fine-grained caption-span positions in one forward per view using verified Unicode/tokenizer masks: (a) `first_caption`, (b) `middle_caption`, (c) `penultimate_caption`, (d) `last_non_punct_caption` (last caption token whose decoded text is not Unicode punctuation/whitespace `P*`/`Z*`, automatically detected without language-specific NLP), (e) `first_half_mean`, (f) `second_half_mean`, (g) `last_caption`, and (h) `caption_mean`. Score BOTH matched-position heads AND the frozen `last_caption` and `caption_mean` heads across all eight positions. Also compute within-image token-to-token feature variance along the caption span per language.

**Readouts:** Position-by-position diagonal AUROC, 12-route transfer gap, frozen `last_caption` / `caption_mean` head transfer curves, and within-caption feature dispersion per language, paired on the 360 `SCREEN` images.

**Fitting / supervision boundary:** Unchanged original caption bytes; no punctuation stripping from model input (only readout-index selection); standard FIT/DEV-S/SCREEN splits (`CONFIRM` closed).

**What the result can decide:** If `last_non_punct_caption` or `penultimate_caption` already recovers most of the `+0.080`/`+0.046` pooling reduction and prevents `caption_mean`-head collapse, the Phase 2 effect is localized to terminal-token / EOS-boundary noise (`S05`/`S29`); if only multi-token averages (`first_half_mean`, `second_half_mean`, `caption_mean`) recover it, variance reduction across token positions is essential.

**Interpretation limit:** Tokenization granularity differs across Latin, Devanagari, Bengali, and Telugu scripts, so identical relative token indices correspond to different character/word spans (`S15`, `T10`).

**Method lineage:** S05, S15, S06, S29, T10.

#### E40. Cross-depth and `caption_only` E30 head × pooling swap replication

**Origin:** Phase 2 review. **Question link:** G9–Q6. **Compute mode:** CPU crossed scoring across all four fixed depths and `caption_only`.

**Triggered by:** Phase 2 `E29` showed `caption_only` reproduced `80%` of Qwen's (`+0.0640` vs `+0.0798`) and `66%` of Gemma's (`+0.0304` vs `+0.0460`) midpoint pooling gap reduction, while Phase 2 `E30` tested only midpoint `image_caption`.

**Question:** Does `E30`'s asymmetric `head_last_on_mean` gain and `head_mean_on_last` collapse replicate under `caption_only` (without image input) and across quarter, three-quarter, and final decoder depths?

**Concrete comparison:** Execute the exact Phase 2 `E30` 2×2 head × pooling swap (`last_on_last`, `mean_on_mean`, `head_last_on_mean`, `head_mean_on_last`, with identical depth/hook/dimension/row checks and `atol=0` matched self-checks): (1) on `caption_only` at midpoint (directly paired with Phase 2's `image_caption` midpoint `E30` on identical `(2000, 360)` bootstrap draws to compute the paired `image_caption − caption_only` interaction difference), and (2) across all four fixed depths (`L/4, L/2, 3L/4, L`) in both conditions.

**Readouts:** Paired fixed-head feature gains, head × pooling interaction, off-distribution collapse flags, and `image_caption − caption_only` swap contrasts across depth.

**Fitting / supervision boundary:** Strictly reuses frozen matched source heads/scalers; zero refitting; `CONFIRM` closed.

**What the result can decide:** If `caption_only` exhibits the same asymmetric `head_last_on_mean` gain without image input, the E30 mechanism is primarily a language-decoder caption-pooling property rather than a visual-grounding effect (`S16`/`S05`); depth profiles localize whether the asymmetry vanishes at final layer `L` (`T40`/`S31`).

**Interpretation limit:** Comparing `image_caption` and `caption_only` changes the input distribution and cannot causally decompose visual vs textual contributions (`E02` limit, `S16`).

**Method lineage:** S05, S31, S16, T40.

#### E41. Label-free input-covariance alignment versus supervised calibration ladder (`E11 × E17` bridge)

**Origin:** Phase 2 review. **Question link:** G9–Q6. **Compute mode:** CPU feature adaptation, covariance alignment, calibration, and paired evaluation.

**Triggered by:** Phase 2 `E11` achieved `+0.2013` NLL / `+0.0429` Brier gain in Qwen on `caption_mean` with **zero target labels** — nearly matching Phase 2 `E17`'s **180-label target-supervised** `target_dev_c` NLL gain (`+0.2103`) on `last_caption` — while recovering `<1.7%` of the residual AUROC gap (`+0.0005` Qwen, `+0.0003` Gemma).

**Question:** Can label-free FIT input-statistic adaptation (diagonal scaling, full-covariance whitening, and composition with source-DEV-C calibration) match target-supervised probability calibration without target labels, and does second-order cross-coordinate covariance alignment recover any of the `98.3%` residual AUROC gap missed by diagonal scaling?

**Concrete comparison:** On **both** `last_caption` and `caption_mean` at midpoint (and final depth), evaluate a strictly ordered supervision ladder on identical 360 `SCREEN` images: (1) `raw` (`source_only_transfer`); (2) `source_dev_c` E17 `temp_intercept` (`source_dev_c_calibrated`, 0 target inputs/labels); (3) `E11` diagonal `mean_shift` and `mean_scale` (`target_fit_input_adapted`, 0 target labels); (4) **`E11_cov` regularized full-covariance alignment / CORAL whitening** (`H_t` centered and whitened by shrunk `Sigma_t^{-1/2}` and re-colored by `Sigma_s^{1/2}` inside a source-FIT PCA basis `r ∈ {64, 256}`, ridge shrinkage selected on source/target FIT split without target labels — `target_fit_input_adapted`, 0 target labels); (5) **`E11 + source_dev_c` composition** (still **0 target labels**); (6) `target_dev_c` E17 `temp_intercept` (`target_dev_c_supervised_calibration`, 180 target labels); and (7) `E11 + target_dev_c` composition.

**Readouts:** Paired `AUROC`/`AP` gap reduction AND `NLL`/`Brier` gains vs `raw`, vs `FIT-prior`, and vs `target_dev_c`, plus 0.5-decision flip rates, on all 12 directed routes.

**Fitting / supervision boundary:** Every supervision tier explicitly labeled per `M2 §8.2`; `E11_cov` uses only unlabeled target `FIT` inputs (no target labels, no image-pair correspondence required — contrasting directly with `E12`'s image-paired Procrustes map!).

**What the result can decide:** (a) If `E11 + source_dev_c` matches `target_dev_c` in NLL/Brier on both `last_caption` and `caption_mean` (including beating FIT-prior in Qwen where `source_dev_c` alone failed by `−0.1003`!), probability transfer is solvable without target labels; (b) if full-covariance whitening still fails to move AUROC beyond `E11`'s `+0.0005`, the residual `G_res` is definitively non-second-order / rotational (`E12`) or content-driven.

**Interpretation limit:** Unpaired covariance matching aligns marginal feature ellipsoids, which can still mismatch rotated semantic axes (`T04`, `T14`, `M2 §8.3`).

**Method lineage:** T04, T14, T27, S33, S39.

#### E42. Sparse coordinate/neuron-subset overlap and L1-regularized readout portability

**Origin:** Phase 2 review. **Question link:** G9–Q6. **Compute mode:** New CPU L1/ElasticNet sparse fits & coordinate-overlap analysis.

**Triggered by:** Phase 2 `E11` eliminated per-coordinate mean/scale mismatch as a cause of the residual `caption_mean` AUROC gap (`+0.0005` Qwen, `+0.0003` Gemma), leaving open whether dense L2 heads rely on language-specific coordinates that sparser coordinate selection would drop.

**Question:** Do independently fitted category heads across English, Hindi, Bengali and Telugu rely on overlapping or disjoint coordinate subsets, and does L1/ElasticNet sparsity improve or hurt cross-language portability relative to dense L2 heads?

**Concrete comparison:** At midpoint (`last_caption` and `caption_mean`) on `FIT`/`DEV-S`/`SCREEN`, fit matched-budget L1-regularized and ElasticNet (`l1_ratio = 0.5`) binary logistic heads alongside Phase 1's dense L2 heads (same 4-value `C` grid, selected on source `DEV-S`, identical source-FIT scaler). Measure: (1) cross-language Jaccard and signed overlap of active nonzero coordinates across `en/hi/bn/te` normalized against within-language `FIT` split-half stability (`S38`/`S41`), (2) held-out diagonal and 12-route transfer `AUROC`/`AP`/`Brier`/`NLL` vs dense L2 (`S44` accuracy-sparsity Pareto frontier), and (3) a `S30` target-`DEV-S`-guided coordinate-pruning diagnostic (explicitly labeled target-supervised upper bound) testing whether an axis-aligned subset of source-active coordinates closes `G_res`.

**Readouts:** Active-coordinate counts, cross-language vs split-half overlap ratios, Pareto curves of transfer gap vs sparsity, and paired L1-minus-L2 transfer differences.

**Fitting / supervision boundary:** Source-only selection for main L1/ElasticNet arms; any target-`DEV-S` subset pruning (`S30`) strictly labeled target-supervised diagnostic and never evaluated on `DEV-S`.

**What the result can decide:** If L1 sparsity reduces transfer gaps and reveals high cross-language coordinate overlap, `G_res` reflects dense L2 overfitting to language-specific nuisance dimensions (`S38`/`S41`); if sparse heads worsen transfer and show low overlap even below split-half stability, category information is distributed/rotated across coordinates rather than localized to shared neurons.

**Interpretation limit:** Correlated features cause L1 to pick unstable individual coordinates arbitrarily; split-half stability is mandatory before interpreting low overlap (`S41`, `M1 §5`).

**Method lineage:** S38, S41, S30, S44.

#### E43. Few-shot target calibration curves and hierarchical per-category shrinkage

**Origin:** Phase 2 review. **Question link:** G9–Q6. **Compute mode:** CPU nested DEV-C fitting and SCREEN evaluation.

**Triggered by:** Phase 2 `E17` showed a sharp split between `source_dev_c` (`+0.0397` NLL in Qwen, still `−0.1003` worse than FIT-prior) and `target_dev_c:temp_intercept` (`+0.2103` NLL in Qwen, `+0.1274` in Gemma, beating FIT-prior in both models while flipping `7.83%`/`3.77%` of 0.5-decisions) using all 180 target `DEV-C` images and only a global 2-parameter `(T, b)` transform.

**Question:** How many labeled target examples are needed to recover `E17`'s target-calibration gain, and does regularized per-category `(T_k, b_k)` shrinkage improve probability quality beyond global 2-parameter scaling?

**Concrete comparison:** On `last_caption` and `caption_mean` midpoint frozen source heads (`12` off-diagonal routes/model), sample nested deterministic target `DEV-C` subsets of size `n ∈ {15, 30, 60, 120, 180}` (3 fixed hash-ranked draws per size, evaluated on the fixed 360 `SCREEN` images) and compare: (a) global `temp` and `temp_intercept` (`E17`), (b) **hierarchical per-category intercept/temperature shrinkage** (`log T_k = log T_global + delta_k`, `b_k = b_global + beta_k` with L2 penalty `lambda * (||delta||^2 + ||beta||^2)` selected via inner 5-fold image-group CV inside the `n`-image `DEV-C` subset, never touching `SCREEN`), and (c) `source_dev_c` global `(T, b)` as the `n = 0` anchor.

**Readouts:** Learning curves of paired `SCREEN` NLL and Brier gain (vs raw and vs FIT-prior) as a function of `n`, per-category calibration residuals, 0.5-decision flip rates, and strict `<= 1e-12` per-category AUROC/AP invariance checks.

**Fitting / supervision boundary:** Strictly labeled `target_dev_c_supervised_calibration` with explicit `n` target-label budget (`T27`); `SCREEN` never selects shrinkage `lambda` or `(T_k, b_k)`; `CONFIRM` closed.

**What the result can decide:** Rapid saturation at `n = 15–30` shows target-supervised calibration is practically cheap even for Qwen; substantial gains from per-category shrinkage over global `(T, b)` reveal category-specific logit-shift heterogeneity hidden by E17's global 2-parameter model (`S33`, `S12`).

**Interpretation limit:** Small `n` subsets (`15–30`) have sparse positives for rarer primary categories, so hierarchical shrinkage toward global `(T, b)` is essential to avoid variance blow-up; positive scaling/shifts still cannot alter per-category ranking.

**Method lineage:** S33, S12, T27.

#### E44. Effect of pooling, covariate scaling, and calibration on selective-confidence coverage and retained risk (`E19 × Phase 2`)

**Origin:** Phase 2 review (connecting back to Phase 1 `E19`). **Question link:** G9. **Compute mode:** CPU cutoff transfer and selective-risk evaluation.

**Triggered by:** Phase 1 `E19` found that raw `last_caption` source `DEV-C` confidence cutoffs suffered cross-lingual coverage drift (`70.1%` Qwen, range `62.3–76.3%`, at nominal `75%`) and high transferred retained risk (`18.8%` Qwen, `13.0%` Gemma), while Phase 2 showed that `caption_mean` (`E29`), label-free `E11` `mean_scale`, and `E17` calibration each dramatically reduce logit-scale / proper-loss distortion.

**Question:** Do Phase 2's pooling (`caption_mean`), label-free FIT covariate scaling (`E11`), and `DEV-C` calibration (`E17`) fix cross-lingual selective-coverage drift and lower retained risk under `E19`'s confidence-cutoff protocol?

**Concrete comparison:** Apply `E19`'s exact nominal `50%`, `75%`, and `90%` source-`DEV-C` confidence-cutoff policy (`c = max(p, 1-p)`, including exact tie handling) on `SCREEN` across five arms on identical 360 images: (1) `last_caption` raw (Phase 1 `E19` baseline), (2) `last_caption` + `source_dev_c` `E17` `temp_intercept`, (3) `last_caption` + `target_dev_c` `E17` `temp_intercept` (target-supervised), (4) `caption_mean` raw, and (5) `caption_mean` + `E11` label-free `mean_scale` (computing source `DEV-C` cutoffs on the matched representation).

**Readouts:** Actual target coverage vs nominal target (`|coverage - nominal|` drift), retained risk vs base error and score-blind risk at matched coverage, positive vs negative retention rates, and explicit support status flags (`>= 20` retained errors/corrects per stratum).

**Fitting / supervision boundary:** Source-`DEV-C` cutoffs remain frozen at `SCREEN` evaluation; supervision tier of each arm (`source_only_transfer`, `source_dev_c_calibrated`, `target_fit_input_adapted`, `target_dev_c_supervised_calibration`) kept strictly separate; Phase 1 `E19` artifacts untouched.

**What the result can decide:** If `caption_mean + E11` eliminates coverage drift and cuts retained risk without target labels, Phase 1 `E19`'s triage failure was a logit-scale/pooling artifact rather than broken confidence geometry; persistent coverage/risk deficits under calibrated `caption_mean` directly justify running `E20` (learned correctness head).

**Interpretation limit:** Selective-risk strata on 360 `SCREEN` images retain finite-sample support limits (especially at high retention/low error); macro risk improvements must be checked alongside positive-class retention so low risk is not bought solely by discarding positives (`E19` lesson, `S33`, `S47`).

**Method lineage:** S33, S47, T27.

#### E45. Difference-of-means prototypes and CSLS density-corrected neighbor readouts

**Origin:** Phase 2 review. **Question link:** G9–Q6. **Compute mode:** CPU non-parametric / prototype scoring on frozen midpoint features.

**Triggered by:** Phase 2 `E30` (strong hyperplane × pooling asymmetry), `E11` (logit-scale sensitivity of L2 linear heads), and `E07` (small Qwen draw-2 shift `+0.0086` on draw-0-fitted logistic hyperplanes) raise the question of whether parametric L2 logistic boundaries and cross-lingual hubness drive part of the remaining transfer penalty.

**Question:** Do zero-optimization prototype directions (`S20`) or density-corrected nearest-neighbor readouts (`T05` CSLS / `T02` inverted softmax) exhibit smaller cross-language ranking gaps or greater pooling/caption stability than L2 logistic heads?

**Concrete comparison:** On midpoint `last_caption` and `caption_mean` features (`image_caption` and `caption_only`; optionally evaluated across `E07` draws 0, 1, 2), compare Phase 1/2's L2 logistic heads against three alternative readout families built strictly from source `FIT` (with `k`/temperature selected on source `DEV-S`): (1) **S20 difference-of-means prototype** (`w_k = mu_{+,k} - mu_{-,k}` on source-FIT standardized features, zero hyperparameter tuning), (2) **L2-normalized cosine `k`-NN** over the source-`FIT` bank (`k ∈ {10, 25, 50}`), and (3) **T05 CSLS / T02 inverted-softmax density-corrected `k`-NN** (subtracting half the mean top-`m` target-`FIT` neighborhood cosine similarity to counter cross-lingual hubness — explicitly labeled `target_fit_input_adapted`, zero target labels!).

**Readouts:** Within-context diagonal and 12-route transfer `AUROC` and `AP` (primary ranking metrics; similarity/CSLS scores are explicitly NOT treated as calibrated probabilities per `M2 §7.2`), paired gaps relative to L2 logistic heads, and hubness skewness diagnostics (`T02`/`T05`) across `last_caption` vs `caption_mean`.

**Fitting / supervision boundary:** Source-`FIT` reference bank excludes all `SCREEN` images and their captions (`M2 §8.5`); `S20` and cosine `k`-NN are `source_only_transfer`; CSLS using target-`FIT` unlabeled density is `target_fit_input_adapted`. If proper scores are ever reported for prototypes/neighbors, they require a separately labeled `DEV-C` calibration layer.

**What the result can decide:** Smaller transfer gaps under CSLS than cosine `k`-NN or L2 logistic heads implicate cross-lingual hubness (`T02`/`T05`); if `S20` prototypes already preserve `E30`'s asymmetric pooling gain, the pooling advantage is a property of class centroids rather than L2 discriminative margins.

**Interpretation limit:** Non-parametric neighbor/prototype scores are not calibrated probabilities and can be sensitive to category prevalence and co-occurrence (`S20`, `T05`, `M2 §7.2`).

**Method lineage:** S20, T02, T05, T42.

## 14. Additional preliminary candidate from Phase 1–3 outcomes

The independent candidate screen used the measured results in `phase1.md`, `phase2.md` and `phase3.md`. E46 was completed in Phase 3 Part 3. Its [decision register and model outputs](phase3.md#e46-results-review--21-november-2026) are available.

#### E46. Does stable average transfer conceal changes in individual category decisions across caption views?

**Why this test.** Phase 1 E25 found substantial same-image disagreement between caption languages with a fixed head. Phase 2 E07 found relatively small changes in average transfer gaps across alternative captions on its supported views, leaving open whether gained and lost decisions canceled in the aggregate. Phase 3 E40 found a head-by-pooling interaction even with captions alone. E23 observed different image-swap responses across matched pool/head systems. This motivates measuring individual decision turnover directly.

**Comparison.** At the two fixed midpoints, use the existing combined-input draw-0 and draw-k scores, k in {1, 2}. On each pair of eligible target contexts, keep only images where both target captions actually changed from draw 0. Keep the image, category label, known mask, pooling, source head and 0.5 threshold fixed. Use source heads from outside the target pair for the primary transfer comparison. For target contexts A and B, compare the average decision disagreement over **A0↔Ak and B0↔Bk** against the average over **A0↔B0 and Ak↔Bk**. The contrast uses the same four predictions per image and category. Calculate it separately for the matched last-caption and caption-mean systems, then compare the two within-versus-between contrasts using common image draws. The matching head changes with pooling across systems, so this comparison estimates a system difference. Report class-stratified correct-to-wrong and wrong-to-correct changes within contexts, common errors, and absolute accuracies on exactly those cells. Use Kendall's tau-b between the paired score rankings over the same images as a secondary check of whether threshold flips coincide with changes in ordering. Mark constant rankings undefined. Prior work evaluates response consistency across rephrasings and languages. Here the endpoint is frozen-readout turnover across independently authored caption views. [MM-R³](https://aclanthology.org/2025.findings-acl.246/), [VQA-Rephrasings](https://openaccess.thecvf.com/content_CVPR_2019/html/Shah_Cycle-Consistency_for_Robust_Visual_Question_Answering_CVPR_2019_paper.html), [Traveling Across Languages](https://arxiv.org/abs/2505.15075)

**Validity and feasibility.** The released SCREEN captions and labels reproduce draw 0 and give paired changed-text intersections of 103/101 images for English–Hindi, 92/89 for English–Telugu and 105/97 for Hindi–Telugu (draws 1/2). Using the established 20-known-positive and 20-known-negative floor in every pair and draw, the common panel contains seven primary roots (body part, building, clothing, furniture, person, plant and sky). Bind that restricted panel and verify the support on the actual score joins before analysis. Use the same panel for both models and both poolings. Bengali may be a source head but has no E07 alternate target caption. Keep sparsely supported error strata descriptive and report the counts. Bootstrap by image with common draws across pools, heads, languages and repeated captions. Verify zero disagreement for identical reused views as a join and determinism control. Authenticate the model, caption IDs, pool and head lineage for the E07 predictions and the draw-0 anchors. This can run on CPU if the saved prediction inventory is complete. A compatible fresh score is acceptable where a needed reusable artifact is missing. Only caption and label metadata were checked for this design. Keep `CONFIRM` closed. The result applies to these paired changed-caption subsets. Caption selection, wording and mentioned content all vary, so the difference between within- and between-context disagreement cannot identify a causal effect of language.

**Decision.** Before examining the new statistic, set a minimum decision-relevant turnover rate and a practical equivalence margin for the paired difference. Prioritize caption-view robustness if within-context turnover is substantial and the interval for the difference lies within the equivalence margin. A decision-relevant excess of between-context turnover motivates a caption-context portability question. Credit the mean-pooling system with better decision stability only if changes in absolute errors and common wrong decisions support that interpretation. Small or imprecise effects leave the candidate in reserve.

**Why one addition.** Another cross-depth/grid scan would largely repeat E39/E40. A larger map or a new learned correctness head would add capacity before establishing what the errors need. A default trial of extra calibration or selective-risk variants would revisit E41/E44 without a distinct decision. This test isolates an unresolved instance-level question left by the completed runs.

## 15. Preliminary reserve after E46

These two candidates can be run independently. Neither is a prerequisite for starting the chosen post-preliminary study. Both use released image-presence labels and keep CONFIRM closed.

#### E47. When two caption contexts flag equally many images, do they still flag different images?

**Evidence and decision.** E25 found cross-context disagreement at 0.5. E17 showed that a rank-preserving calibration can change decisions. E46 found that the caption-mean system disagreed more often between languages than between alternate captions within one language, by 14.34 points in Qwen and 4.90 in Gemma. A context-wide score shift could move images past 0.5 while preserving their order perfectly. Alternatively, a change of context could change *which* images get prioritized. E46's full-list Kendall correlation and E19/E44's retention of confident decisions do not measure membership of the positive set at a common size.

**Comparison.** Freeze the E46 caption-mean midpoint systems, two outside-pair heads, seven roots, both alternate draws and the English/Hindi/Telugu paired cohorts. Within each head, root, pair and draw, rank the same known images separately in each of the four caption views. Give all four views the same positive-call budget: set the fraction to the root's released FIT prevalence, then round to the nearest image. This rule uses no SCREEN outcomes. Compute the fraction of images selected in exactly one view per edge. Compare the same two between-context edges against the two within-context edges as in E46. Report the fixed-0.5 result on these identical images alongside the equal-budget result, plus the change in the fraction of true positives among selected images. The latter distinguishes replacing a correct selection with an error from exchanging two equally valid selections.

**Checks and interpretation.** Require nonempty selected and unselected sets. Report the score ties at the selection boundary and bound the membership contrast over admissible tied selections if ties could change the decision. Recompute ranks and budgets inside each shared image bootstrap draw, keeping repeated copies of an image together through fractional weighting at the boundary. Verify that identical rankings under a strictly increasing score transformation give zero turnover at equal budgets. Freeze a practical margin before scoring (proposed ±2 percentage points). If the between-minus-within interval clears +2 points in both checkpoints, pursue context-dependent image prioritization. If both intervals lie inside the margin despite the positive fixed-threshold gaps, prioritize operating-point sensitivity at this budget. Other outcomes remain model-specific or unresolved. This is a retrospective cohort comparison. It cannot identify a language effect or establish how a threshold would perform on future images.

#### E48. Does combining independent image and caption scores explain the transfer performance of the joint readout?

**Evidence and decision.** In E02 the image-only encoder already reached 0.947/0.945 AUROC in Qwen/Gemma, while adding the image to the caption raised midpoint AUROC by 0.062/0.012. E29 and E40 showed how strongly the joint readout depends on pooling. E23 found that changing the image moves joint scores even with the caption fixed. None measured what a simple combination of the separately read image and caption could recover on the *same images*. This comparison can distinguish three useful leads: visual evidence alone suffices at this endpoint, the unimodal scores have complementary transferable information, or the joint representation offers an additional advantage.

**Comparison.** Use authentic draw-0 captions in all four languages, both models, the released 14-root primary panel and known mask. Use the image encoder and the caption-only and image-plus-caption midpoint caption-mean readouts. Where necessary, score frozen heads afresh, including on source DEV-C. For each source, standardize the two unimodal logits per root using source DEV-C only. Choose one mixing weight shared across roots on that source's DEV-C by macro AUROC from {0, .25, .5, .75, 1}; settle ties by a fixed rule before scoring. Freeze the mixture for all three other target languages. Retain both single-score endpoints and the joint score. The image-only component is the same per image in all languages. Use identical image IDs and masks in every arm. Require all primary roots to have estimable heads, both classes and nonconstant calibration inputs in the source panel, and publish support by root. An unsupported panel leaves the primary comparison unresolved.

**Readout and stopping rule.** Compare the mixture with *each* unimodal endpoint and the joint readout using paired AUROC differences on the 12 transfer routes. Show the four diagonals and absolute AUROCs to detect a small transfer gap caused by a low diagonal. Bootstrap shared image IDs across arms, routes and roots, conditional on the source-fitted rule. Freeze ±0.01 macro AUROC as the proposed practical margin before opening new comparisons. A mixture beating both components beyond the margin in both models supports following up complementary signals. A joint score also beating the mixture beyond the margin motivates testing information available in the joint readout. If image-only is equivalent to both the mixture and the joint score, deprioritize fusion for broad presence. If image-only outperforms both, investigate loss of visual discrimination after caption conditioning. Use paired intervals for all decisions and retain mixed or imprecise outcomes as such. Any joint advantage is relative to this additive baseline; nonlinear interactions and causal use require separate evidence.

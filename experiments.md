# Experiments behind the paper

This is a methods companion to [synthesis.md](synthesis.md). It covers the completed preliminary and post-preliminary work behind **asymmetric pooling portability**, **token position versus aggregation**, the **residual transfer gap**, and the **caption-only and image-input controls**. The notes below give the scientific design and what each experiment established. Effect sizes, intervals, and result tables are in the synthesis and linked phase reports.

## Shared framework

- Use XM3600 images paired with their original English, Hindi, Bengali and Telugu captions. The captions were independently authored. The same image-presence labels apply to the four views. Keep unknown labels masked and use the fixed 14-category primary macro from the 25-category panel.
- Split by image, keeping all of an image's captions together. Estimate probe weights and feature scaling on FIT, and select regularization using the source context's DEV-S. Freeze the VLM and the source probe before transfer. SCREEN is exploratory. CONFIRM was reserved for the locked follow-up.
- For a directed route `s → t`, let `T` be AUROC from the frozen source probe on the target's captions, and `D` be AUROC on those same target rows from the target context's own probe, with corresponding training and evaluation pools. The gap is `G = D − T`. Average the twelve directed off-diagonal routes equally, pairing each with its own receiving diagonal. AUROC measures how well a readout ranks image-category presence.
- For a given trained head, switching the scoring pool from last to mean changes transfer by `ΔT` and the diagonal by `ΔD`. The reduction in the gap is `ΔT − ΔD`. Define each head-by-pool interaction as the last-trained head's change minus the mean-trained head's change. The gap-reduction interaction is therefore `I_G = I_T − I_D`. Form comparisons within shared image bootstrap draws. Captions, routes, token draws and checkpoints are repeated views of the images.

## Preliminary experiments · Qwen and Gemma

### E01 · Establish the transfer penalty

**Why.** Establish how much category signal a linear readout can access in its own context and what changes when that readout transfers.

1. Give the frozen VLM each image and its original caption in each context. Read the last caption-token state at the four scheduled decoder depths.
2. At each depth, fit separate category probes and scalers for each source context. Freeze them after source-only fitting and selection.
3. Score all four source probes on each of the four receiving contexts on SCREEN, giving four diagonals and twelve transfers at each depth.
4. Evaluate ranking and probability quality separately. Pair each transfer with the receiving diagonal on the same images, and measure the route-specific penalty and how it varies by depth.

**Conclusion.** Strong same-context category accessibility coexisted with a directional transfer penalty. Ranking and probability losses followed different patterns. This established the reference against which later work measured the residual. [E01 review](phase1.md#e01--accessible-category-information-and-transfer-penalties)

### E02 · Compare combined, caption-only and image-only evidence

**Why.** Determine whether the labels are readable from captions alone and whether including the image changes that readout.

1. For each original caption, extract caption-defined decoder features with its image present and with text alone. Align the images, captions, scheduled depths and readout positions across conditions.
2. Separately extract image-only encoder and projector representations. Each is a visual reference for the image, shared across caption contexts.
3. Fit separate, matched-capacity probes for each feature source on FIT and select on source DEV-S. Evaluate the two caption-bearing conditions on the same SCREEN images using both within-context and transferred routes.
4. Compute combined-minus-caption-only score changes and compare the transfer gaps under the two inputs. Evaluate encoder and projector references separately because they use different representation sites.

**Conclusion.** Adding the image improved category ranking on average in both checkpoints, with variation across routes and depths. The image-only sites also carried strong category signal. Removing the image changes the model input distribution, so the comparison cannot quantify the visual share of the combined-input result. [E02–E04 review](phase1.md#e02e04--input-evidence-shallow-predictors-and-pooling)

### E03 · Measure shallow caption predictability

**Why.** Check whether a simple text baseline can recover image labels from the released captions.

1. Use the original caption draw and shared image labels on the same image splits. Build separate word TF-IDF, literal-character TF-IDF and log-length representations for each language. Build a pooled character TF-IDF reference across all four languages.
2. Learn vocabularies, document frequencies and feature scaling on FIT. Train category classifiers with the same source-only selection boundary. In the pooled reference, weight the caption views so each image contributes equally.
3. Evaluate within-context ranking on SCREEN and compare shallow references with caption-only neural scores on matched images and known label cells.

**Conclusion.** Character TF-IDF was a substantial baseline and substantially stronger than caption length. The captions carry category-predictive lexical signal, including possible associations with categories they never name. [E03 design](phase1.md#24-e03-preprocessing-specification) · [E03 review](phase1.md#e02e04--input-evidence-shallow-predictors-and-pooling)

### E04 · Establish pooling sensitivity with matched probes

**Why.** Check whether the transfer penalty depends on how the caption states are summarized.

1. From the same caption-bearing VLM inputs, extract the natural last-caption state and the mean of the authenticated caption-token states, with image and role tokens outside the mean.
2. Use a separately trained and selected probe for each pool and depth. Evaluate each probe on its matching pool over the same SCREEN routes and label masks.
3. Compare last and mean for absolute ranking and inspect their receiving-diagonal and transfer scores. Derive the midpoint residual gap from those scores as an exploratory point contrast.

**Conclusion.** Mean pooling improved midpoint ranking and left a smaller positive transfer gap. Gains were less uniform at the final depth. This matched-probe comparison changed both head and feature pool, motivating the crossed design. [E04 review](phase1.md#e02e04--input-evidence-shallow-predictors-and-pooling)

### E29 · Measure paired gap reduction and the residual

**Why.** Test the midpoint gap reduction directly and check whether it also occurs with caption-only inputs.

1. Take E04's two matched head-and-pool systems at the fixed midpoint. Use existing SCREEN scores for both combined input and caption-only input on the same images.
2. For each input and each pool, pair every transferred AUROC with its receiving diagonal and compute `G(last)` and `G(mean)`.
3. Recompute `G(last) − G(mean)` and the residual `G(mean)` within each shared image draw. Use the combined-input analysis for the primary decision and caption-only as a diagnostic. Apply the prespecified support and accessibility criteria before proceeding to head swaps.

**Conclusion.** The combined-input penalty shrank under matched mean pooling and a positive residual remained. Gap reduction also appeared in the caption-only condition, establishing that an image is unnecessary for that particular pattern. The two conditions cannot apportion the combined effect between modalities. [E29 design](phase2.md#23-branch-a--e29-cpu-paired-pooling-gap-contrast-and-gate-publication) · [Phase 2 review](phase2.md#phase-2-results-review--decision-register--20-november-2026)

### E30 · Cross the trained head with the scoring pool

**Why.** Distinguish the effect of switching readout features under a fixed probe from the effect of changing the fitted probe.

1. Use combined input at the decoder midpoint. Keep the original last-trained and mean-trained probes, each with its FIT scaler and intercept.
2. Evaluate both probes on both pools, reusing the two matched cells and scoring the two crossed cells. Apply the same swap to the target's own probe for each receiving diagonal.
3. Within each image draw, compare mean versus last under each fixed head. Also compare head families at fixed evaluation pools. Compute absolute transfer, receiving-diagonal and gap contrasts from the same four cells.

**Conclusion.** The gap-reduction gain depended on the trained head. E30's decision summary used gap reduction, which motivated explicit reconciliation with the absolute-transfer endpoint in postlim. [E30 design](phase2.md#33-branch-a--e30-cpu-head--pooling-swap-at-fixed-midpoint) · [Endpoint audit](P1.md#2-recompute-and-reconcile-the-four-cell-anchor)

### E40 · Extend the crossed design across depth and input

**Why.** Check whether the midpoint result is confined to that layer or to image-plus-caption input.

1. Extend the E30 four-cell design to the four scheduled depths under both combined and caption-only inputs. At each depth and condition, use the probes and scalers trained for that exact feature family.
2. Score matched and crossed source-to-target routes and the corresponding receiving diagonals on aligned SCREEN images. Carry the accepted E30 midpoint comparison forward as a consistency check.
3. Compute the fixed-head pooling effects and the head-by-pool interaction for every depth and condition. Compare combined and caption-only contrasts within the same image draws. Read the decision-summary interaction on its gap-reduction endpoint.

**Conclusion.** The positive gap-reduction interaction extended across the tested depths and persisted with captions alone. This supports a caption-side route to the observed pattern while leaving its contribution to the combined-input results open. [Phase 3 design and review](phase3.md#phase-3-results-review--21-november-2026)

### E39 · Test alternative singletons and half-caption pooling

**Why.** Examine whether another single caption position can recover the pooling gain and whether a narrower span helps.

1. Use the same caption token span under combined and caption-only input at the scheduled depths. Extract the first, middle, penultimate, last non-punctuation and natural last states, plus first-half, second-half and full-caption means.
2. Score each view through both frozen head families without refitting. Compare each alternative with the natural last state under the same head on SCREEN. Use the full-mean gain as a reference for how much an alternative recovers.
3. Examine the paired alternative-minus-last comparison across receiving contexts and input conditions. Keep the natural last anchor distinct from the position-matched singleton used in later work.

**Conclusion.** The tested terminal substitutions underperformed the natural last state at midpoint, whereas second-half averaging improved transfer with the last-trained head. Half-span averaging changes both token count and coverage, motivating the later matched-pair comparison. [E39 design and review](phase3.md#b33-frozen-worker-specifications--disjoint-file-ownership)

### E23 · Swap images while holding captions fixed

**Why.** Test whether a probe score responds to the shown image when caption wording is held constant.

1. For each category, freeze deterministic disjoint positive/negative SCREEN pairs from known image labels without opening model scores. Use the same pairs across caption contexts.
2. Score the authentic pairs and both reciprocal crossed inputs. Keep each caption unchanged while switching the image from its owner to the other image in the pair. Extract both midpoint pools.
3. Within each pooling system use the corresponding frozen source probe. For the negative-image caption, take the probe's probability with a positive image shown minus its authentic probability. For the positive-image caption, take its authentic probability minus its probability with a negative image shown. Average the two signed changes toward the shown image.
4. Compare mean and last pooling on the signed response, using paired image weights inherited from both members. As a companion, normalize the mean response by the mean authentic positive–negative score difference.

**Conclusion.** Caption-mean systems showed a larger signed response to the shown image, with stronger decision evidence in Qwen than Gemma. The normalized contrast stayed unresolved. The crossed inputs can introduce distribution shift, and the comparison uses matched head-and-pool systems. It bounds the interpretation of the main results without establishing a causal visual share of CONFIRM AUROC. [E23 design and review](phase3.md#phase-3-results-review--21-november-2026)

### E11 · Test a marginal explanation for the residual gap

**Why.** Check how much of the caption-mean transfer penalty is recoverable through per-coordinate alignment across contexts.

1. Estimate source and target means and scales from original caption-mean features on the same paired FIT images. Use no target labels for adaptation.
2. On SCREEN apply the unchanged source probe to the original target features, mean-shifted features, and features shifted and rescaled into the source's coordinate means and scales.
3. Keep receiving diagonals fixed and compare off-diagonal ranking and proper-loss changes on shared draws. Check that mean shifting adds a constant per-head logit offset and preserves ranking.

**Conclusion.** Marginal alignment recovered very little of the residual AUROC gap despite improving probability losses. This is a preliminary diagnostic for alignment across contexts. The postlim rescaling test instead switches view statistics within a source context. [E11 design](phase2.md#34-branch-b--e11-cpu-fit-only-meanscale-covariate-adjustment-on-caption_mean)

### E46 · Optional context for reference-dependent conclusions

**Why.** Check whether aggregate robustness across caption draws conceals changes in individual decisions. This informs the interpretation of gap comparisons on a separate endpoint.

1. Reuse E07's unchanged-source readouts with original and alternate captions on the same images. Use the fixed changed-caption SCREEN cohorts for English, Hindi and Telugu target pairs and the seven supported roots.
2. For each matched head-and-pool system, turn scores into decisions at the frozen threshold. Measure disagreement across original and alternate captions within each context and disagreement across contexts at each draw. Form the between-minus-within difference on the same cells.
3. Compare last and mean on disagreement, absolute error and shared errors, retaining paired image uncertainty.

**Conclusion.** The mean system reduced disagreement and error, yet the between-minus-within gap grew because within-context disagreement fell more. This is a separate illustration of reference sensitivity for decisions. The residual AUROC claim comes from the crossed pooling comparison. [E46 design and review](phase3.md#e46-results-review--21-november-2026)

## Post-preliminary experiments · Qwen, Gemma and Aya

### P1 Part B and Part C · Reproduce and reconcile the four-cell SCREEN comparison

**Why.** Check whether the crossed result holds across the three checkpoints and determine why the earlier gap finding and the new absolute interaction disagree in sign.

1. Use each checkpoint's decoder midpoint with combined input and original captions. Fit and freeze Aya's two head families under the same source-only rules. Retain the existing Qwen and Gemma heads.
2. Score both pooling views with both frozen heads across all transfer and receiving-diagonal routes. Use the full SCREEN anchor and separately defined token-eligible model and shared cohorts to check whether cohort choice changes the comparison.
3. For each head and paired draw, form absolute transfer, receiving-diagonal and gap changes. Test Part B's original positive absolute interaction gate on its stated endpoint.
4. In Part C, reproduce the four-cell scores and reconcile the compatible E30 midpoint comparison with Part B. Check the gap endpoint used by E30 and its E40 extension against Part B's absolute-transfer definition. Verify `I_G = I_T − I_D`. Compare the residual under mean scoring for both trained heads and keep the corresponding absolute scores alongside it.

**Conclusion.** The original positive absolute interaction gate failed. The absolute interaction was negative and the gap-reduction interaction positive because the diagonal interaction was more negative. Mean scoring left a transfer penalty. The two signed endpoints motivated the revised hypothesis locked for CONFIRM. [Part B results](P1.md#part-b-results-review--22-november-2026) · [Part C reconciliation](P1.md#2-recompute-and-reconcile-the-four-cell-anchor)

### P1 Part B · Equal-count position and fixed-pair aggregation

**Why.** Separate a later-position advantage from the benefit of averaging states.

1. On token-eligible captions, sample two ordered positions in each caption half using fixed, repeated draws. Use the same positions across scoring arms for a given caption and preserve the frozen probes.
2. At count one, compute singleton AUROC for each sampled state. Average the singleton AUROCs within each half and compare late with early.
3. For each half, average the two affine logits before computing the pair-mean AUROC. Compare it with the average of the two separately measured singleton AUROCs. Use the last-trained head as primary and repeat with the mean-trained head as a sensitivity check.
4. Keep the transfer and receiving-diagonal scores paired on the same images. Average halves and token draws according to the frozen design.

**Conclusion.** The benefit of a later singleton varied by checkpoint and head. Pair means beat the average singleton, motivating a stricter test against the later member of the same pair. [Part B design](P1.md#3-score-position-and-aggregation-in-the-same-analysis) · [Part B results](P1.md#reported-screen-decision-register)

### P1 Part C · Compare the two-token mean with the later singleton

**Why.** Determine whether averaging adds ranking value when the later state is already available, and whether it helps transfer more than within-context ranking.

1. Reuse the exact sampled pairs, frozen heads and SCREEN cohorts from Part B. Within each half and draw use the later member as the singleton comparator.
2. Compute AUROC for the pair-mean logit and the later singleton independently. Take their paired difference and average halves and token draws with equal weights for the primary result.
3. Apply the same comparison to the receiving diagonal, then subtract its gain from the transfer gain inside each paired image draw. Check both trained heads and retain the separate half and language panels.

**Conclusion.** Pair means beat the later member in absolute transfer for all three checkpoints and improved receiving diagonals too. The SCREEN evidence for a transfer-specific gain was weaker. This became the main aggregation candidate for CONFIRM. [Part C design and results](P1.md#3-test-the-later-singleton-alternative-and-the-transfer-specific-gain)

### P1 Part C · Test cross-pool rescaling

**Why.** Check whether the reverse swap loses ranking because the frozen mean-trained head receives features scaled for a different pool.

1. Keep the head coefficients, intercept, evaluated features, images, routes and masks fixed. Use FIT means and scales from the source context for both allowed pools.
2. Score the original training-view scaler, a mean-only substitution, and the evaluation-view mean-and-scale substitution. Apply the same policy to the corresponding receiving diagonal. Check the original scores against the four-cell anchor.
3. Compare alternate versus original ranking, primarily for the mean-trained head receiving last-caption features. Compute transfer and diagonal changes separately before measuring gap change. Use the mean-only arm as a constant-offset ranking check.

**Conclusion.** The tested rescaling did not establish consequential absolute reverse-swap recovery. Receiving diagonals recovered more in the point estimates, and the mean-only contrast was practically equivalent. Broader explanations of the reverse loss remain open. [Rescaling design and review](P1.md#part-c-stage-3--test-cross-pool-scaling-under-frozen-readouts)

### P1 Part C · Compare four-token and two-token budgets

**Why.** Check whether using more states improves ranking and whether the result depends on adjacent pairing.

1. Take the same four ordered positions from each saved draw. Form the four-token mean and the two adjacent pairs `(1,2)`, `(3,4)` and two spread pairs `(1,3)`, `(2,4)`.
2. With the frozen probe, compute AUROC for each pair mean separately before averaging the two AUROCs within each pairing scheme. Compare the four-token AUROC with both two-token references. Use spread versus adjacent to assess span at fixed count and matched marginal position exposure.
3. Compare transfer and its receiving diagonal within each shared draw. Keep the last-trained head primary and the mean-trained head as a sensitivity check.

**Conclusion.** The four-token mean improved absolute transfer over both two-token references. The primary gap change was practically equivalent, and the fixed-count span comparison left the role of span unresolved. [Quartet design](P1.md#2-score-the-locked-quartet-on-cpu) · [Part C outcomes](P1.md#stage-5-review-and-outcomes)

### P3 · Locked confirmation of portability and aggregation

**Why.** Test the SCREEN-derived comparisons on images that had been held out from the preliminary and explanation tests.

1. Before opening CONFIRM scores, lock the three checkpoints, source heads, decoder midpoints, combined-input caption views, label masks, support floor, contrasts, practical margin and multiplicity rule.
2. On the full 720-image anchor, apply the four-cell design. Test **H1**, the mean-minus-last absolute transfer gain under the last-trained head. Test **H2** as the conjunction of a negative absolute-transfer interaction and a positive gap-reduction interaction in the original last-head-minus-mean-head orientation.
3. For **H3**, use the common subset whose four captions have at least four authenticated content tokens in every model. Under the frozen last-trained head, compare the two-token mean with the later singleton from each of the original 16 paired draws, with equal weighting of caption halves. Carry the receiving-diagonal and gap contrasts as companions.
4. Apply the same paired image weights to all arms and models, restricting them to the matched cohort for H3. Use the locked one-sided `0.05 / 3` bound, strict `+0.015` AUROC margin and valid-draw floor. Require every model and required component to pass within a family. Keep the full four-cell scores and residual gaps as descriptive companion estimates.

**Conclusion.** All three families passed under the lock. The residual gap remained positive for both head families scoring mean features across the three checkpoints. Smaller gaps could coexist with worse absolute transfer. H3 supports an absolute ranking gain with limited evidence for a practically large transfer-specific gain. CONFIRM uses combined input, so its visual interpretation relies on the preliminary controls. [Locked protocol and review](P3.md#primary-contrasts-and-success-rules) · [Synthesis](synthesis.md)

## Post-preliminary verification

### P4 · Independently replay the locked results

**Why.** Verify that the headlines and residual-gap interpretation reproduce from the frozen scores.

1. Bind the authenticated logits, image order, labels, masks, cohorts and bootstrap draws. Implement the weighted tied-rank AUROC and contrast arithmetic independently.
2. Regenerate the four-cell and token-pair tables, main and companion contrasts, intervals and decisions. Recalculate the signs from the underlying cells and compare full-precision results and support with the original reports.

**Conclusion.** The independent replay reproduced the decisions and companion estimates without discrepancies. [P4 replay](P4.md#verified-replay-results--23-november-2026)

### P4 · Audit related images

**Why.** Check whether detectable visual links threaten the held-out split or the image-level uncertainty estimates.

1. Freeze the detector and routing rules without probe outcomes. Compare all image pairs by fingerprint and verify candidates using decoded equality, pixel agreement or geometric overlap. Track attribution cues separately.
2. Check verified links for CONFIRM-to-earlier-split exposure and dependence within CONFIRM. These triggers govern exclusions and cluster resampling respectively.

**Conclusion.** The sole verified visual link joined FIT and SCREEN, so neither sensitivity was triggered for CONFIRM. Same-event dependence could still make image-level intervals too narrow. The available attribution metadata could not establish those event links. [Audit closeout](P4.md#completed-phase-4-follow-up--related-image-audit)

The postlim fixed-head image-swap extension remains on hold. Second-benchmark replication is deferred. [Postlim visual-control design](postlim.md#3-test-category-specific-visual-sensitivity-at-a-fixed-head) · [External replication entry](P4.md#pending-phase-4-work--second-benchmark-replication)

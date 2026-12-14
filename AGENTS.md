# Instructions for all Research chats

## Colab worker delivery

For new notebooks, publish large worker payloads and overlays as versioned files under the project's persistent Drive root. Put the Drive-relative filename and expected SHA-256 in the setup cell. Verify the bytes before importing the worker or unpacking the overlay. Keep settings and execution cells short and keep the worker source in the repository.

## Stage 5 coordinator foundation

Read the Stage 5 section of `plan.md` and [the Stage 5 worker handoff](docs/stage5_interfaces.md). Both worker branches use the first commit adding that handoff as their common base. Keep model and shared E03 reports independently executable on CPU. Use the explicit accepted Stage 4 release path and SHA-256, reuse its analysis tables, and keep CONFIRM closed. Fixture checks and code integration do not establish production reporting or a scientific finding.

## Stage 4 worker integration — 19 November 2026

Follow [the Stage 4 runbook](docs/stage4_runbook.md) for the accepted Stage 3 registry pointer, CPU notebook order, shared prediction handoffs and release validation. The Stage 3 registry carries all 145 ordinary systems and its independent readback. Stage 4 worker implementations and notebooks are integrated. Production readiness evidence, scoring, analyses and final Stage 4 acceptance come from the mounted run.

## Stage 4 coordinator foundation — 19 November 2026

The worker-facing APIs and file ownership are documented in [docs/stage4_interfaces.md](docs/stage4_interfaces.md). Use the immutable commit first adding that file as the four worker branches' common base. The CPU preparation and validation notebooks are coordinator-owned. Accepted Stage 3 production inputs are required for Stage 4 preparation. A complete accepted Stage 4 release requires integration and actual worker outputs.

## Stage 4 planning freeze — 18 November 2026

Read [the Stage 4 specification](docs/stage4_contracts.md) before implementing scoring or analysis. Stage 4 requires the final accepted Stage 3 registry with its G0 gate and independent readback. The gate has been verified unflagged (p=0.362 across 145 groups). The final registry was pending at planning. Use frozen ordinary readouts on accepted Stage 2 numeric features with Stage 4 split authorization. Keep DEV-C limited to E19 source diagonals, use SCREEN for the fixed scoring inventory, and keep CONFIRM closed. Share canonical logits, matched cohorts and paired resampling across E01/E02/E03/E04/E19/E25. Verify the Stage 4 release before giving it to Stage 5 for integration.

## Stage 3 solver-budget amendment — 17 November 2026

Read docs/stage3_solver_amendment.md before resuming the original Stage 3 plan.
The diagnostic-only pooled-character seed0 C=10 head converged at 5511 iterations;
the original 5000 cap was insufficient. The only numerical change is a uniform
third cold-start 20000 attempt after unchanged 1000/5000 attempts fail. No objective,
tolerance, C, target, scaler, dependency or selection change is authorized. Use
the explicit amend-budget migration/new identity and checked compatibility receipt
to retain completed original ordinary/G0 units without rewriting old artifacts.
Do not bypass the plan guard or promote diagnostic coefficients to accepted fits.
Initialize shared output directories once before parallel Drive writers, then
flush/unmount/remount. Preserve each worker's explicit latest complete/failure
indexes. This software amendment does not establish production Stage 3 acceptance.

## Stage 3 worker integration — 16 November 2026

Both worker implementations are integrated with the canonical runtime correction.
Read docs/stage3_runbook.md for the required profile/ordinary/G0/reduction/final
validation sequence. All Stage 3 notebooks use CPU; E03 runs once. Their setup
defaults select integrated phase1, never an uncorrected worker branch. G0 resume
checks completed-score row joins using expected_group_rows metadata instead of
reloading unused SCREEN vectors. Existing score/candidate/statistic hashes and
semantic checks remain enforced. This is software integration, not production
acceptance: mounted plan binding, ownership configuration, actual representative
measurements, all fit/control coverage and the final registry remain pending.

## Stage 3 executable foundation — 16 November 2026

The coordinator foundation is implemented under src/stage3 with CPU preparation/validation notebooks in scripts/stage3. Read docs/stage3_interfaces.md before worker coding; its first-add commit is the immutable implementation base for both workers, recoverable with `git log --diff-filter=A --format=%H -- docs/stage3_interfaces.md`. Earlier planning commit 0ed0f79 is not that base. The ordinary worker owns fit_readouts.py/notebook and tests/test_stage3_fits.py; G0 owns run_g0.py/notebook and tests/test_stage3_g0.py. Shared modules remain coordinator-owned. Use the frozen public imports, typed FitPlan/session/reference semantics, one numerical engine, explicit recovery references and disjoint group ownership. Only the ordinary producer publishes each group's statistics; G0 reuses that reference. Preparation owns the shared assignments.

The numeric-only accepted-suite reader checks metadata, record/target/split provenance and consumed float32 payloads without any image/archive/model calls. It uses Stage 2's exact planned_rows identity including per-chunk row indexes/feature keys. Bounded byte snapshots and current raw/transformed matrices are reused across categories/Cs/control seeds; roles are checked on every use. Run indexes bind explicit references without another scan of unused matrices. No Stage 1/2 source, protocol, features or specification was changed. Stage 3 scientific fitting, complete controls, worker scheduling and mounted production acceptance have not run here. Fixture checks are software evidence, not research results; see reports/stage3_foundation.md for actual checks and remaining gates. Older planning-only implementation-status statements below are historical; their scientific constraints remain binding.

## Stage 3 planning update — 16 November 2026

Read docs/stage3_contracts.md, docs/stage3_ownership.md and reports/stage3_planning.md before Stage 3 implementation. stage3-plan.v1 review revision 2 specifies the CPU-only source-FIT statistics/logistic engine, fractional pooled weights and explicit sum-loss/L2 convention, fixed solver/retry/C-selection rules, 145 system inventory, matched three-seed G0 pipeline and conditional global diagnostic. Implement the coordinator-owned numeric-only accepted-suite reader: wrapping existing recursive Stage 2 loaders would repeat image and feature scans. Verify metadata/consumed payloads once per bounded session, reuse verified bytes across relevant fits/sites/languages, and retain cheap role guards on every access. Preserve existing Stage 2 APIs/artifacts; reference-equivalence, corruption/role and unique-read-count fixtures are required. No Stage 3 code or tests/runs are created by planning. All workers must use a future coordinator-frozen executable numerical/cache interface base. Do not fit real heads before an accepted Stage 2 suite binding or score ordinary SCREEN data before the G0 gate; the only Stage 3 SCREEN use is the declared control diagnostic. No raw-image/VLM work, new human labels, reserve experiments, calibrators or scientific outcomes are introduced.

Latest Stage 2 evidence: the user supplied final validate_stage2 status=passed at `results/stage2-validation/20261116T010841Z-17d614fe5da340b4b6c036a431fc6be8/_COMPLETE.json`, relative to PHASE1_ROOT. This supersedes older pending-suite/production status notes below. It is user-reported evidence, not an independent Drive inspection by this planning review. First Stage 3 preparation verifies and binds this exact suite/children; do not request another full Stage 2 validation/extraction merely for a documentation update. Component pointers remain: Gemma final progress `results/stage2-validation/20261115T194931Z-981808136bd548d1ab53b26cde27bd78/_COMPLETE.json` (12 releases); E03 `cache/shared/stage2-e03-checkpoints/20261116T003047Z-bd8e195ceb664e52a71ccb5b20f584bf/_COMPLETE.json` (complete=true); Qwen below. Current Stage 3 v1 requires the complete suite; earlier partial-release fitting overlap was an architectural proposal, not its enabled production gate.

Stage 3 durable units: one source-statistics artifact per group, complete 25-head C blocks, small selection indexes, control-only SCREEN scores and one all-1,999-draw null maximum summary per group across all three seeds. The 100-draw batches are RAM computation only, not routine Drive checkpoints. Assign one producer per shared statistic/assignment and disjoint fit-group ownership. Retain completed candidates/selection diagnostics because they prevent refits and support audit; do not save per-iteration/per-head states, FIT logits, ranks, standardized feature copies or duplicate selected weights. Source metadata/representative timings must cover both models, sparse word/character, pooled character and length inputs before bulk work; use actual scheduled C=0.01/C=10 true and seed-0 blocks and reuse them. Stream progress with compute/read/hash/write timing, never buffer the entire child log until exit. Stage 4 loads selected heads/scalers without source FIT arrays and publishes canonical logits once for E01/E19/E25 consumers; cheap probabilities/decisions are derived in memory unless measured reuse justifies persistence. Keep numerical-fit identity separate from documentation/orchestration and later analysis settings.

## Stage 3 onward: user-required cross-script reuse

The user explicitly wants expensive/reused results cached and completed work checkpointed so separate scripts do not recalculate them. Apply this when specifying Stages 3-5; this preference is not a new experiment or full Stage 3 implementation plan. Reuse the immutable Stage 2 features and E03 fitted preprocessors. Store source-FIT scalers/statistics once for identical rows/weights/recipes, complete fitted readout blocks and their C-grid/convergence/DEV-S selection records, frozen selected-system identities, and full G0 permutation/mask identities and completed control results. Stage 4 publishes canonical logits/probabilities once for all downstream consumers, including E19/E25. Persist E19 source-DEV-C confidence cutoffs, expensive metric/resampling summaries and final report tables, keyed to those exact upstream predictions. Additional calibrators/maps are cached only if later experiments actually schedule them; this does not add them to the initial block.

Use PHASE1_ROOT cache/checkpoints/predictions/results namespaces and shared readers rather than copying arrays per experiment/script. Keys must bind the relevant model/execution, feature/site/condition, exact image/split/target/mask identities, training/preprocessing/weighting/solver/C/seed settings, versions and upstream hashes. Analysis settings must not invalidate raw features or unchanged fitted heads. Keep incomplete attempts non-consumable, complete immutable units resumable, and models separate under one MODEL-variable implementation. Checkpoint meaningful completed fit/control/analysis blocks; do not save model weights, every optimizer iteration, cheap temporary arrays or duplicate full datasets merely because a script ran. Verify full integrity at producer/consumer/resume boundaries, retain cheap split/role guards on every use, and avoid repeated whole-dataset scans when an immutable verified in-process representation is already available. Exact grouping/frequency is fixed during Stage 3 design and profiling; no active Stage 2 job or frozen cache semantics are changed by this note.

Latest user-supplied Stage 2 progress: Qwen extraction reported passed with 12 feature releases, final progress manifest `results/stage2-validation/20261115T145109Z-db60be580ce94592bb89ed666f3ecfab/_COMPLETE.json` and resource report `results/stage2-validation/20261115T130139Z-e5bfbe8666b7432a9b05975f6ab040c2/_COMPLETE.json`, relative to PHASE1_ROOT. Consumers must verify the referenced artifacts before fitting. This is not an independently inspected full suite pass; Gemma/E03/final suite acceptance are separate.

## Latest software integration — 15 November 2026

Shared Stage 2 base 986f812ac6e3811a035391738e295bf55043369a and worker heads 388579ff6b2020d5a6db6c23f162d956d536923a (E03) and ab446367df7caea902a5165ff2f90de01b3d154f (extraction) are integrated on phase1. All four notebook entry points now live under scripts/stage2, backed by src/stage2 modules. Read docs/stage2_runbook.md and reports/stage2_integration.md before execution. The combined 78-test suite passed locally, as did post-fix notebook checks and read-only real-data inventory compilation; no actual Stage 2 L4 extraction or production E03 preprocessing occurred here. Earlier planning/foundation statements that workers were not implemented are historical; production Stage 2 completion remains pending. Preserve frozen shared interfaces and scientific/Stage 1 configurations. Use integrated phase1 for Colab, not worker branch defaults.

## Coordinator foundation implementation update — 15 November 2026

- The executable Stage 2 worker base is the phase1 commit first adding docs/stage2_interfaces.md, not the earlier planning commit. Recover its SHA with `git log --diff-filter=A --format=%H -- docs/stage2_interfaces.md`, or use the full SHA supplied in the coordinator handoff. Both extraction and E03 chats must branch from that immutable commit.
- Import shared callables from src/stage2/interfaces.py. Coordinator-owned features.py/text.py are serializers/readers, not worker implementations. Workers own the distinct files listed in docs/stage2_interfaces.md and must report necessary shared changes before modifying stable interfaces.
- The intended Drazr Drive connection was verified. Both separate model-validation payloads and both final smoke payloads were read through that connection and matched their original completion checksums. All four passed at d73133ce51247f10dd6bc7af35ee9fe9b59ed517. Relevant inference/contract/validation sources remain byte-identical. This is stronger evidence than the prior user-log-only record; it is not new L4 execution or a mounted full readiness receipt.
- The missing separate Qwen validation pointer was located: smoke/280535919b08cad218a47706a293d398b3ee691200becc37d68eb9b6573ba16c/20261115T043216Z-65cc67f45eea4c98b731fc0db1d7cc43. Full hashes and original links are in reports/stage2_existing_evidence.json. Do not request an expensive rerun merely to recover this pointer.
- Run prepare_stage2.ipynb against the actual mounted root to verify common data and generated configurations and publish typed plans/receipts. Shared E03 planning remains independent of GPU readiness. New worker runtimes must check actual execution identity and perform first-FIT bridge/public equality and storage readback. No Stage 2 arrays or completed suite were generated here. This current update supersedes older planning-only status below.

Read plan.md, research.md and the relevant prelim.md cards before coding. Also read docs/stage1_contracts.md and docs/stage1_ownership.md before Stage 1 implementation; their frozen APIs and file ownership apply to both worker branches. Use M1.md/M2.md for methodological inspiration. The historical references/analysis.md does not override the current questions or data constraints.

For Stage 2 planning/implementation, also read docs/stage2_contracts.md, docs/stage2_ownership.md and reports/stage2_planning.md. Stage 2 is now specified as stage2-plan.v1; no Stage 2 code or runtime artifacts were created by that planning task. Its extraction/E03 workstreams must use a future coordinator-committed executable-interface base, not mistake the planning commit for an implemented API freeze.

Stage 1 implementations and notebook entry points exist. The Stage 2 coordinator shared foundation is implemented; extraction/E03 workers and Stage 2 runtime acceptance remain pending. Read docs/stage2_interfaces.md and reports/stage2_implementation.md for executable APIs and current ownership. Do not claim later stages, experiments, Drive durability or model runs are complete because files/directories exist. Use the evidence-qualified status below, rather than older planning statements, for the latest handoff.

- Every model-dependent notebook uses one MODEL selector, qwen or gemma; its shared implementation accepts --model. Resolve exact pinned configuration through a shared registry. Use adapters for architecture-specific code. Do not invent a default checkpoint/revision or silently change model precision/template/processor policy.
- Model-independent preparation runs once. Preserve the common image IDs, caption selections, 25-category order, known-cell masks and image-group partitions across models/languages. All caption views of an image stay in one partition.
- Use original English/Hindi/Bengali/Telugu captions and shared image-presence labels. Captions are independently written, not verified translations. Do not use Bengali/Telugu mention proxies or interpret presence as caption mention, object count, relation, OCR or cultural gold.
- No new human semantic annotation/verification, dataset enrichment, base-model updates, activation patching, steering or free-caption judging. Automatic preparation, model execution and diagnostic readout fitting are allowed.
- Keep CONFIRM out of preliminary model preprocessing, features, scores and outcome inspection. Released-ID completeness/support metadata may be checked. Never reroll a split for an appealing model result.
- Respect FIT / DEV-S / DEV-C / SCREEN roles in prelim.md. Never fit source scalers, select layers or tune models using SCREEN; never describe target-supervised fitting as unchanged-source transfer.
- Preserve the invalid plant.n.02 cell for image 6a20677eee04fd08 as unknown. Keep all 25 targets; use the fixed 14-category primary cohort only when the actual audited population/support matches. Unsupported metrics stay undefined, not zero.
- Store persistent caches, shards, features, checkpoints, predictions and logs under configurable PHASE1_ROOT, pointing to Drive's phase1 folder. Separate shared data artifacts from model/configuration/run namespaces. Never overwrite another job's shard or append concurrently to a shared file. Verify upstream completion/hashes before consumption.
- Share extraction where inputs/masks/sites really permit it and reuse E01 predictions for E19/E25. A shared filename or model-family alias alone does not prove cache compatibility.
- Use the user-requested Stage 1 notebooks as entry points, with reusable Python implementations in src/stage1. Preserve resolved configs/seeds, independent execution processes and resumable outputs. Do not duplicate shared logic per experiment/model without a substantive reason.
- Keep datasets, weights and runtime arrays out of ordinary Git history. Commit reproducibility metadata, source hashes, small manifests, code and documentation. Never commit credentials, access tokens or local secret configuration.
- Each chat owns specified files. Use phase1 as integration branch and distinct task branches/worktrees for parallel changes. Coordinate changes to shared contracts, registry, helpers and plan.md with their owner; review integration before marking a whole stage done. Routine authorized work does not require an extra approval checkpoint.
- G0 is staged: initial data/adapter smoke checks precede bulk work; full shuffled-label controls finish after real feature caches exist, before scientific interpretation. Smoke outputs are not scientific evidence or final checkpoints.

If current instructions conflict with a historical note, follow the user's current instructions and the frozen current protocol. Make necessary changes explicit, preserve unrelated work, and report actual validation and remaining gaps honestly.

User-requested Stage 1 entry points are now notebooks in scripts/stage1. Keep reusable implementations in src/stage1 and preserve reproducibility, model selection, provenance and validity rules. Do not recreate removed Stage 1 CLI entry files without a new need.

## Session decisions and operational handoff — 15 November 2026

### Repository and accounts

- Repository: https://github.com/Drazr/Research. Use the Drazr GitHub connection for writes, not another connected account. phase1 is the integration branch; main is not the target for routine Stage 1 updates.
- Use the intended Drazr Drive connection. Google Drive and GitHub connections are independent. Earlier connector checks returned another account despite the intended connection being present. Do not infer current connector identity from that historical check or from the active GitHub account. Colab's authenticated Drive mount is also separate from the Codex Drive connector.
- The user runs notebooks in Colab. Actual model runs happen there; this local Windows checkout does not have the selected L4/model runtime. Report user-supplied execution evidence separately from checks performed locally.

### Persistent storage and the prepared data

- Colab PHASE1_ROOT: `/content/drive/MyDrive/phase1`. Mount the intended account at `/content/drive` before using it. Keep paths configurable for other machines; no implicit local fallback.
- The user successfully prepared and validated data through this mounted root. This establishes accessible mounted artifacts and the reported validation pass; it does not establish every Drive sync/remount or concurrent-writer guarantee.
- Dataset manifest (reuse for both models and every model notebook):

  ```text
  /content/drive/MyDrive/phase1/shared/8cf019d18a28a8bb18540f4ce2e26b17fc0af15a12c8d016138dc99c397c855a/manifests/54825d236efcd88cc5252918ebce6d1dad6109ef10a244281f262204bc6cc5bd/_COMPLETE.json
  ```

- Protocol fingerprint: `8cf019d18a28a8bb18540f4ce2e26b17fc0af15a12c8d016138dc99c397c855a`. Dataset fingerprint: `54825d236efcd88cc5252918ebce6d1dad6109ef10a244281f262204bc6cc5bd`.
- Frozen population: 3,600 images, 14,400 selected original-caption records across en/hi/bn/te, all 25 targets with a known mask and a 14-category primary cohort. Image partitions: FIT 2,160, DEV-S 180, DEV-C 180, SCREEN 360, CONFIRM 720. Do not rerun preparation merely because a model adapter or notebook changed; recheck the completed artifact and compatibility instead.
- Keep datasets, source caches, model_cache, runtime-configuration caches, feature shards, readout checkpoints, predictions and logs under PHASE1_ROOT. Raw/frozen base weights and diagnostic readout checkpoints are different artifacts. Preserve immutable completed artifacts, unique run IDs and checksum verification. No hard-link dependency; the source cache uses streamed copies and completion manifests.

### Selected models and numerical policy

- Qwen: `Qwen/Qwen2.5-VL-3B-Instruct`, revision `66285546d2b821cf421d4f5eb2576359d3770cd3`.
- Gemma: `google/gemma-3-4b-it`, revision `093f9f388b31de276ce2de164bdc2081324b9767`.
- Runtime: full NVIDIA L4, roughly 24 GB nominal VRAM; batch one, dense bfloat16, no quantization, frozen eval mode, eager attention, no generation, maximum 1,024 processed tokens with rejection rather than truncation. On one L4 run models sequentially; independent L4s may run separate model jobs. These settings are model-specific execution choices, not model-independent checkpoints or guarantees for later bulk workloads.
- Qwen processor pixels: min 3,136 / max 200,704. Gemma pan-and-scan disabled. Slow/PIL image processor and fast text tokenizer are explicit. Do not equate these architectures' image preprocessing or visual stages.
- Same-device repeat tolerances are initially atol=rtol=0; investigate a mismatch before documenting any policy change. Do not silently loosen tolerances to obtain a pass.
- Exact selected dependencies live in requirements-l4.txt and resolved configs, including torch 2.9.1, torchvision 0.24.1 and transformers 4.57.6. These are direct pins, not a complete transitive lock. Record installed versions; do not casually upgrade to suppress a deprecation warning.
- configs/models.json is a pinned registry skeleton, not a substitute for each model's generated runtime configuration. Gemma's template/token metadata is resolved through authorized model access. Use the exact matching models.json printed by configure_l4; never use another model's artifact or assume the alias alone identifies it.

### Notebook execution and configuration handoff

1. Run `scripts/stage1/stage1_cpu.ipynb` on CPU: preparation then validation, automatically passing the manifest. This is shared work, run once for both models.
2. For each MODEL separately, on L4 run `configure_l4.ipynb` then `validate_model.ipynb` then `run_validity_smoke.ipynb`. Continue only after each reports passed. configure_l4 requires the real L4/version checks but performs metadata resolution, not weight inference. The latter two load the actual VLM.
3. Notebooks call shared implementations under src/stage1 in separate processes. The five former scripts/stage1 Python entry files were removed at the user's request. Notebook cells do not define __file__; do not tell the user to paste an unmodified CLI body into a cell.
4. Every notebook/runtime has its own variables. Set MODEL before selecting MODEL_CONFIG. Replace DATASET_MANIFEST and MODEL_CONFIG placeholders in the settings cell, or override them after settings and before execution. Check `.is_file()` after mounting Drive. Rerunning settings can reset overrides. Fresh notebooks do not inherit variables from earlier notebooks.
5. CPU outputs do not select a model config. configure_l4 prints a new models_config path on every successful run. Use that exact per-model path in validation and smoke; avoid stale mappings from earlier chat messages. Preserve prior artifacts rather than overwriting them.
6. Use a clean phase1 checkout and record its actual commit. Do not pull changes midway through an active run. After updating code, rerun notebook setup to refresh CODE_COMMIT and common arguments. Current notebooks explicitly require the runtime-configuration artifact's code_commit to match the checkout; rerun lightweight configure_l4 if that gate reports a mismatch. Never forge an artifact's code_commit or bypass the guard. Documentation-only commits do not retroactively invalidate historical reports at their original commit, but this implementation's exact-commit gate still applies to newly launched runs.

### Hugging Face authentication

- Gemma is gated. The user obtained access and successfully configured it after authenticating. That does not authenticate a different Colab runtime automatically.
- Enable notebook access to the `HF_TOKEN` Colab secret in each Gemma notebook. The authentication cell uses an existing HF_TOKEN environment variable, then Colab Secrets, then a hidden prompt; it logs in and exports HF_TOKEN to the child execution process. Use a read-capable token from the same account that has model access. If a stale environment token is present, replace it with the intended secret rather than assuming the secret overrides it.
- Never embed, print or commit tokens. Gemma terms/access approval must be completed by the user. A 401/gated-repository error can mean missing runtime authentication even when configure_l4 previously passed elsewhere. Authenticate in configure, validation and smoke runtimes. Qwen is public and does not require a token.

### Extraction and error lessons

- extraction.v2 makes condition and purpose explicit: image_caption, caption_only, image_only; stage1_smoke permits FIT only, preliminary_features permits FIT/DEV-S/DEV-C/SCREEN. CONFIRM stays closed before IO/tokenization/cache consumption. Image-only is one observation per image, not four language observations. Preserve site/condition compatibility and complete row/view identities.
- Cache identities are layered: execution + input view + physical site for raw features; training targets/splits/masks and fitting recipe for readouts; prediction references and scoring/threshold/bootstrap choices for analyses. Changing a probe C value or analysis metric must not unnecessarily invalidate raw GPU features. Completion checks and full provenance remain required even when mathematical feature keys match.
- Actual Qwen validation exposed a bug: unchanged native captions need not occur verbatim in decoded token text. The fix in commit `d73133ce51247f10dd6bc7af35ee9fe9b59ed517` aligns fast-tokenizer offsets against original serialization, then verifies every non-image processed token, permitting only image-placeholder expansion. Never normalize/change the dataset caption or disable alignment checks to get a pass. Gemma keeps its conservative existing alignment unless evidence supports a tested change.
- Forty CPU regressions passed after that fix. With the actual pinned Qwen tokenizer/template and the deterministic two-FIT-image/four-language selection, 16 caption-condition alignment checks passed and reproduced eight failures of the old decoded-text check. Image expansion in that local check was simulated; it was not L4 inference or a full processor/image execution test.
- TensorFlow oneDNN/CPU-instruction messages and the torch_dtype deprecation warning were not the reported blockers. Diagnose the final JSON status/blockers. A smoke/ artifact directory is also used by model validation; the directory name alone does not prove the final smoke notebook ran.

### Latest observed progress (user-supplied logs; do not overstate)

- CPU preparation and deterministic validation passed. Report relative to PHASE1_ROOT: `shared/8cf019d18a28a8bb18540f4ce2e26b17fc0af15a12c8d016138dc99c397c855a/validation/20261114T223646Z-7444326f00344a1d9d5ba6806d2a0bb4/report.json`.
- Latest reported successful Gemma config: `cache/runtime-configurations/gemma/20261115T042435Z-c81816c4f24e49df82fc30b376c70417/models.json`.
- Latest reported successful Qwen config: `cache/runtime-configurations/qwen/20261115T042448Z-50f4a5c6e98a4a0bb4d8696b3ea0a657/models.json`.
- Gemma model validation subsequently reported passed with no blockers. Artifact: `smoke/ba079306905ee4bbcfbaa8de626437ee3ce2832e2de005abb72a78ee4e6f40c7/20261115T043222Z-b0de75ce0169409c9bddd90ecc6bdbdb`. This was supplied in the validation discussion; its payload has not been independently inspected here.
- The user subsequently supplied and explicitly identified both final run_validity_smoke notebook outputs as passed with no blockers. Qwen artifact: `smoke/280535919b08cad218a47706a293d398b3ee691200becc37d68eb9b6573ba16c/20261115T051925Z-97628c94b3554efd8feb02e243f47ca4`. Gemma artifact: `smoke/ba079306905ee4bbcfbaa8de626437ee3ce2832e2de005abb72a78ee4e6f40c7/20261115T051949Z-0027b8f47b434ef682c03a5fe266b8cf`. These final smoke executions are reported passes, not pending runs. Their payloads/checksums have not been independently inspected here. The separate post-fix Qwen validate_model artifact pointer is not supplied in this chat; locate/verify compatible existing artifacts before proposing a rerun. Do not substitute the less comprehensive smoke report for the model-validation conditions/sites/execution report. Coordinator integration/receipt verification, full Stage 3 G0 and scientific experiments remain pending. Run IDs are historical evidence pointers, not hard-coded future defaults.

### Stage 2 decisions — planning finalized, execution pending

- The user authorized Stage 2 specification before remaining Stage 1 checks finish, explicitly without code. Plan finalization does not waive per-model data/config/actual-validation/final-smoke acceptance. A ready model can proceed independently once its real readiness receipt is verified; E03 CPU preprocessing only needs the accepted common data. Overall Stage 2 still covers both models.
- Stage 2 stores raw features and E03 preprocessing; category-head fitting/full G0 remain Stage 3, scoring/predictions/E19/E25 remain Stage 4. E03 fitting may overlap remaining GPU extraction as downstream Stage 3 work, not silently become Stage 2 outcome inspection.
- Eligible inputs are the same 2,880 non-CONFIRM images, 11,520 caption rows per caption condition, draw 0 only. Per model: image_caption and caption_only at both caption poolings/every fixed depth, plus once-per-image explicit image_only visual references. Both caption poolings share each forward. Exposed combined visual hooks are audited against image-only references; condition identities are not aliases simply because values match.
- Core E04 scope in this implementation is last_caption versus caption_mean. post_caption and decoder visual-token pooling remain explicitly unsupported/not scheduled until independently validated under a versioned plan. Do not claim the full optional E04 catalog ran.
- Storage chunks are 32 independent images, actual tensor batch remains one. FIT/DEV-S/DEV-C/SCREEN produce 68/6/6/12 chunks: 92 image chunks and 276 condition-chunks per model, 25,920 unique core forward inputs before repeat audits. Exact row/site coverage, split guards and checksums govern resume/release; no silently dropped images, truncated captions, newest-file selection or partial-shard consumption.
- E03 has 13 input families: word TF-IDF, literal-character TF-IDF and two log-length columns per language, plus pooled character TF-IDF. Fixed analyzers, vocabulary caps/ties/order, FIT-only IDF formulas, sparse/dense storage and zero-row handling are fully specified in stage2_contracts.md. Do not substitute library defaults or fit on DEV/SCREEN. These outputs are computed once and reused across both VLM comparisons; pooled later fitting preserves equal image weight.
- Implementation will use notebook entry points under scripts/stage2 and reusable modules under src/stage2, with MODEL only where model-dependent. These are reserved future paths, not existing commands. No Stage 2 branch/chat is created by writing an ownership plan. Coordinator freezes shared schemas/readers/readiness/job/release interfaces before separate extraction/E03 implementation workstreams start.
- Stage 2 features live under PHASE1_ROOT with immutable job plans, per-run condition/split chunks and validated release indexes. Required mounted-path readback, token/identity/finite-dimension/repeat/visual audits and restart checks are automatic. Full identities remain in manifests even if directory labels use compact prefixes. Check all stage2_contracts.md requirements before marking completion; full G0 and scientific interpretation are later gates.
- Final Stage 2 review revision 2 binds settings through immutable shared data/E03 plans and separate per-model readiness/job plans. Worker notebooks resolve data/config/evidence paths from those plans instead of repeated manual path cells; one blocked model cannot block the independent CPU plan or another ready model. The coordinator's same-forward evidence bridge preserves existing adapter arithmetic and captures actual input spans with the vectors, with first-FIT equality checks against the public extraction path. Do not add bulk inspect/attention passes to reconstruct discarded evidence. Resource/storage/time estimates come from the first complete chunk and actual dimensions. Pure planning changes do not require rerunning CPU preparation or already passed compatible model runs; preserve evidence at its original commit and verify current compatibility.

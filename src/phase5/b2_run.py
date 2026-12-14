
"""Phase 5 Stage B2 FIT smoke, resumable collection, and split releases."""
from dataclasses import dataclass, replace
from inspect import getsource
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np

from src.common.contracts import ContractError, ModelInput, decoder_depths, fingerprint
from src.common.storage import file_sha256
from src.phase3.gpu_plan import load_phase3_gpu_plan
from src.postlim.aya_setup import identity as aya_identity
from src.stage2.schema import check, plain

from . import prompts
from .b2_adapter import P5Adapter, prompt_identity
from .contracts import AYA, LANGUAGES, MODELS
from .prepare import emit
from .stage2 import cli, load_plan, publish_body, receipt, verify_output

LANES = ("e35", "e38", "aya_midpoint", "aya_e31", "aya_e23", "aya_encoder")
CHUNK_KIND = "p5_b2_chunk"
FEATURE_KIND = "p5_b2_feature_chunk"
FIT_AUDIT_KIND = "p5_b2_fit_inventory_audit"


@dataclass(frozen=True)
class Request:
    row: ModelInput
    condition: str
    category: str | None = None
    arm: str | None = None
    cue: bool | None = None
    visual: bool = False
    owner: str | None = None

    @property
    def key(self):
        captioned = self.condition != "image_only"
        return [self.row.split, self.row.image_id, self.row.language if captioned else None,
                self.row.caption_id if captioned else None, self.owner, self.condition, self.category, self.arm]


def dataset_rows(store, common, roles):
    check(set(roles) <= {"FIT", "DEV-S", "DEV-C", "SCREEN"}, "Closed dataset split")
    ids = {iid: split for split in roles for iid in common["ids"][split]}
    rows = {}
    for record in store.rows(common["dataset"], "records.jsonl"):
        if record["split"] not in roles:
            continue
        row = ModelInput(**record)
        key = row.image_id, row.language
        check(ids.get(row.image_id) == row.split and key not in rows, "Duplicate or foreign caption")
        rows[key] = row
    targets = {}
    for record in store.rows(common["dataset"], "targets.jsonl"):
        if record["split"] not in roles:
            continue
        iid = record["image_id"]
        check(ids.get(iid) == record["split"] and iid not in targets, "Duplicate or foreign target")
        targets[iid] = dict(zip(store.protocol["category_order"], record["values"], strict=True))
    check(set(rows) == set(product(ids, LANGUAGES)) and set(targets) == set(ids), "Incomplete dataset population")
    return rows, targets


def panel(cells):
    return {(iid, cell["category"]) for cell in cells if cell["ready"]
            for ids in cell["members"].values() for iid in ids}


def behavior_requests(plan, lane, rows, targets):
    common, recipes = plan["common"], plan["e38"]
    screen, cats = common["ids"]["SCREEN"], common["categories"]
    visual = panel(recipes["screen_visual_fallback"])
    if lane == "e35":
        neutral = [Request(rows[i, lang], "image_caption", cat, "no_cue", visual=(i, cat) in visual)
                   for i, lang, cat in product(screen, LANGUAGES, cats) if targets[i][cat] is not None]
        image_only = [Request(rows[i, "en"], "image_only", cat, "no_cue")
                      for i, cat in product(screen, cats) if targets[i][cat] is not None]
        joint = [Request(rows[i, lang], "image_caption", arm="joint") for i, lang in product(screen, LANGUAGES)]
        joint += [Request(rows[i, "en"], "image_only", arm="joint") for i in screen]
        limits = plan["expected_coverage"]
        check(len(neutral) + len(image_only) <= limits["e35_binary_upper"] and len(joint) == limits["e35_joint"],
              "E35 exceeds locked inventory")
        return {"neutral": neutral, "image_only": image_only, "joint": joint}
    groups = {"fit": [], "screen_cued": []}
    for component, scope, panel_ids in (("fit", common["ids"]["FIT"], panel(recipes["fit_panels"])),
                                        ("screen_cued", screen, None)):
        for iid, lang, cat in product(scope, LANGUAGES, cats):
            if panel_ids is not None and (iid, cat) not in panel_ids:
                continue
            y = targets[iid][cat]
            if y is None:
                continue
            row = rows[iid, lang]
            if component == "fit":
                groups[component].append(Request(row, "image_caption", cat, "no_cue"))
            groups[component].extend([
                Request(row, "image_caption", cat, "consistent", bool(y), component == "screen_cued" and (iid, cat) in visual),
                Request(row, "image_caption", cat, "contradictory", not bool(y), component == "screen_cued" and (iid, cat) in visual),
            ])
    check(len(groups["fit"]) <= 8064 and len(groups["screen_cued"]) <= plan["expected_coverage"]["e38_screen_cued_upper"],
          "E38 exceeds locked inventory")
    return groups


def canonical_requests(store, plan, lane, rows):
    ids = plan["common"]["ids"]
    if lane == "aya_midpoint":
        return {f"{split.lower()}_{condition}": [Request(rows[i, l], condition) for i, l in product(ids[split], LANGUAGES)]
                for condition in ("image_caption", "caption_only") for split in ("DEV-C", "SCREEN")}, []
    if lane == "aya_e31":
        return {"screen": [Request(rows[i, l], "image_caption") for i, l in product(ids["SCREEN"], LANGUAGES)]}, []
    if lane == "aya_encoder":
        return {role: [Request(rows[i, "en"], "image_only") for i in ids[split]]
                for role, split in (("bank", "FIT"), ("query", "SCREEN"))}, []
    references = []
    for model in ("qwen", "gemma"):
        ref = plan["parity_references"]["e23"][model]["value"]
        e23 = store.json(ref, "body.json")
        check(e23["experiment"] == "E23" and e23["confirm_excluded"] is True, "Wrong E23 lineage")
        references.append((ref, e23["plan"]))
    check(references[0][1] == references[1][1], "Qwen and Gemma E23 pair plans differ")
    plan_ref = references[0][1]
    pairs = load_phase3_gpu_plan(store.root, store.protocol, plan_ref, bind=False)["e23_plan"]
    requests = []
    for chunk in pairs["chunks"]:
        check(chunk["split"] == "SCREEN", "Closed E23 split")
        for pair in chunk["rows"]:
            shown, owner, lang = (pair[k] for k in ("shown_image_id", "caption_owner_image_id", "language"))
            image, caption = rows[shown, lang], rows[owner, lang]
            check(image.image_path == pair["shown_image_path"] and image.image_sha256 == pair["shown_image_sha256"]
                  and caption.caption_id == pair["caption_id"] and caption.caption_text == pair["caption_text"]
                  and shown != owner and pair["caption_draw_key"] == 0, "E23 image/caption lineage mismatch")
            requests.append(Request(replace(image, caption_id=caption.caption_id, caption_text=caption.caption_text),
                                    "image_caption", owner=owner))
    anchors = [Request(rows[r["image_id"], r["language"]], "image_caption", owner=r["image_id"])
               for r in pairs["authentic_parity_sample"]]
    check(len(requests) == pairs["total_swapped_views"], "E23 coverage differs")
    return {"authentic": anchors, "swapped": requests}, [plan_ref] + [r[0] for r in references]


def prepare_request(adapter, request, categories, *, smoke=False):
    purpose = "stage1_smoke" if smoke else "preliminary_features"
    generation = request.arm is not None
    caption = request.row.caption_text if request.condition != "image_only" else None
    text = prompts.prompt(categories, caption, request.category, request.cue) if generation else None
    return adapter.prepare(request.row, request.condition, text=text, generation=generation, purpose=purpose)


def run_behavior(adapter, request, categories, *, smoke=False):
    prepared = prepare_request(adapter, request, categories, smoke=smoke)
    binary = request.category is not None
    choices = adapter.options(prepared, request.row, request.condition) if binary else None
    raw, scores, features, tokens = adapter.behavior(
        prepared, choices=choices, limit=prompts.BINARY_TOKENS if binary else prompts.JOINT_TOKENS,
        state=binary and request.condition == "image_caption", visual=request.visual,
    )
    parsed = prompts.parse_binary(raw) if binary else prompts.parse_joint(raw, categories)
    return dict(key=request.key, cue=request.cue, raw_text=raw, generated_token_ids=tokens, parsed=parsed,
                format_status="valid" if parsed is not None else "invalid", options=choices, logits=scores,
                **prompt_identity(prepared)), features


def run_canonical(adapter, request, categories, lane, attention=False, smoke=False):
    prepared = prepare_request(adapter, request, categories, smoke=smoke)
    multi = lane == "aya_e31"
    features = adapter.canonical(prepared, depths=decoder_depths(len(adapter.blocks)) if multi else [adapter.midpoint],
                                 pool=not multi and lane != "aya_encoder", visual=multi, attention=multi and attention,
                                 encoder=lane == "aya_encoder")
    return dict(key=request.key, caption_tokens=len(prepared.caption), **prompt_identity(prepared)), features


def compare_aya_fit_features(actual, cached, observed_tokens, expected_tokens, pools):
    check(actual.shape == cached.shape and actual.ndim == 2 and actual.shape[0] == len(pools)
          and np.isfinite(actual).all() and np.isfinite(cached).all(), "Invalid Aya FIT parity comparison")
    feature_errors = {}
    for pool, new, old in zip(pools, actual, cached, strict=True):
        new, old = new.astype("f8"), old.astype("f8")
        delta = new - old
        norm = float(np.linalg.norm(old))
        feature_errors[pool] = {"equal": bool(np.array_equal(new, old)),
                                "max_abs_difference": float(np.abs(delta).max()),
                                "different_values": int(np.count_nonzero(delta)),
                                "relative_l2": float(np.linalg.norm(delta) / norm) if norm else None}
    return {"exact": observed_tokens == expected_tokens and all(v["equal"] for v in feature_errors.values()),
            "observed_caption_tokens": observed_tokens, "reference_caption_tokens": expected_tokens,
            "pools": feature_errors}


def check_fit_aya(adapter, store, plan, rows, *, diagnostic=False):
    ref = plan["aya"]["value"]["features"]
    release = store.json(ref, "release.json", "postlim_aya_features")
    chunk = release["chunks"]["FIT"][0]
    index = store.json(chunk, "rows.json", "postlim_aya_feature_chunk")
    vectors = store.array(chunk, "features.npy", "<f4", (len(index), 2, adapter.base.width))
    checks, comparisons = [], []
    for i in range(len(LANGUAGES)):
        _, iid, lang, caption = index[i]["key"]
        row = rows[iid, lang]
        check(aya_identity(row) == index[i]["key"] and row.caption_id == caption, "Wrong Aya FIT parity row")
        item, values = run_canonical(adapter, Request(row, "image_caption"), plan["common"]["categories"],
                                     "aya_midpoint", smoke=True)
        actual = np.stack([values[f"d{adapter.midpoint}_{p}"] for p in release["pools"]])
        outcome = compare_aya_fit_features(actual, vectors[i], item["caption_tokens"], index[i]["caption_tokens"],
                                           release["pools"])
        comparisons.append({"key": list(row.row_key), **outcome})
        if outcome["exact"]:
            checks.append(list(row.row_key))
        elif not diagnostic:
            emit(event="aya_fit_parity_mismatch", gpu=adapter.torch.cuda.get_device_name(0),
                 reference_gpu=release["configuration"]["device"], **comparisons[-1])
            check(False, "Aya baseline FIT feature parity failed")
    return {"ref": ref, "chunk": chunk, "exact_rows": checks, "comparisons": comparisons,
            "exact": len(checks) == len(comparisons), "reference_gpu": release["configuration"]["device"],
            "gpu": adapter.torch.cuda.get_device_name(0)}


def fit_inventory(adapter, candidates, categories, *, store=None, plan_ref=None, resume=None):
    def counts(job):
        prepared = prepare_request(adapter, job, categories, smoke=True)
        return len(prepared.ids), len(prepared.image)

    ref = None
    if plan_ref is not None:
        identity = dict(schema="phase5.b2.fit_inventory_audit.v1", plan_ref=plan_ref, worker="aya_e31",
                        model="aya", scope="FIT", config_identity=fingerprint(adapter.config),
                        row_count=len(candidates), row_inventory=fingerprint([job.key for job in candidates]),
                        preprocessing_identity=fingerprint([getsource(f) for f in
                            (prepare_request, P5Adapter.prepare, P5Adapter.render, P5Adapter.encode, P5Adapter.image)]))
    if resume is not None:
        verify_output(store, resume, FIT_AUDIT_KIND, identity)
        sizes = store.array(resume, "sizes.npy", "<i4", (len(candidates), 2))
        check(np.all(sizes[:,0] > 0) and np.all((sizes[:,1] > 0) & (sizes[:,1] <= sizes[:,0])),
              "Invalid cached Aya FIT token counts")
        ref = resume
    else:
        sizes = np.empty((len(candidates), 2), dtype="<i4")
        for i, job in enumerate(candidates):
            sizes[i] = counts(job)
            if (i + 1) % 512 == 0:
                emit(event="fit_inventory_audit", scanned=i + 1, total=len(candidates))
        if plan_ref is not None:
            ref = publish_body(store, "track_b/plans/aya_e31_fit_inventory", FIT_AUDIT_KIND,
                               identity, [plan_ref], {"sizes": sizes})
    longest, widest, shortest = int(sizes[:,0].argmax()), int(sizes[:,1].argmax()), int(sizes[:,0].argmin())
    if resume is not None:
        for index in sorted({longest, widest, shortest}):
            check(tuple(sizes[index]) == counts(candidates[index]), "Cached Aya FIT fixture token counts changed")
        emit(event="aya_e31_fit_inventory_reused", rows=len(candidates))
    if ref is not None:
        receipt("P5_B2_AYA_E31_FIT_AUDIT", ref)
    return {"longest_fit_sequence": candidates[longest], "max_fit_visual_tokens": candidates[widest]}, candidates[shortest], ref


def smoke(adapter, store, plan, lane, model, fit, targets, *, e31_disk_cache=None, plan_ref=None,
          fit_audit=None, fit_audit_only=False):
    categories = plan["common"]["categories"]
    prompts.fixtures(categories)
    sample = {l: fit[plan["fit_smoke_seed_rows"][l], l] for l in LANGUAGES}
    behavior = lane in ("e35", "e38")
    attention = False
    attention_reason = None
    parity = None
    if behavior:
        cat = categories[0]
        fixtures = {f"{l}_neutral": Request(row, "image_caption", cat, "no_cue", visual=True)
                    for l, row in sample.items()}
        row = sample["en"]
        fixtures.update(image_only_binary=Request(row, "image_only", cat, "no_cue"),
                        image_only_joint=Request(row, "image_only", arm="joint"),
                        joint=Request(row, "image_caption", arm="joint"),
                        cue_present=Request(row, "image_caption", cat, "fixture_cue", True),
                        cue_absent=Request(row, "image_caption", cat, "fixture_cue", False))
        expected = {v["fixture"]: v["choices"] for v in plan["tokenizer_fixtures"][model]["value"]["fixture_rows"]}
        evaluate = lambda job: run_behavior(adapter, job, categories, smoke=True)
    else:
        parity = check_fit_aya(adapter, store, plan, fit)
        condition = "image_only" if lane == "aya_encoder" else "image_caption"
        fixtures = {l: Request(row, condition) for l, row in sample.items()}
        if lane == "aya_midpoint":
            fixtures.update({l+"_caption_only": Request(row, "caption_only") for l, row in sample.items()})
        evaluate = lambda job: run_canonical(adapter, job, categories, lane, attention, smoke=True)

    # Find the exact longest eligible encoded fixture and largest image span.
    # All eligible FIT caption views are used for canonical extraction.
    if behavior and lane == "e38":
        fit_cells = panel(plan["e38"]["fit_panels"])
        candidates = [Request(fit[i, l], "image_caption", c, arm, cue)
                      for i, c in sorted(fit_cells) for l in LANGUAGES
                      for arm, cue in (("no_cue", None), ("consistent", bool(targets[i][c])),
                                       ("contradictory", not bool(targets[i][c])))]
    elif behavior:
        candidates = [Request(row, "image_caption", arm="joint") for row in fit.values()]
        candidates += list(fixtures.values())
    else:
        conditions = (("image_caption", "caption_only") if lane == "aya_midpoint" else
                      ("image_only",) if lane == "aya_encoder" else ("image_caption",))
        candidates = [Request(row, condition) for row in fit.values()
                      if lane != "aya_encoder" or row.language == "en" for condition in conditions]
    largest, shortest, audit_ref = fit_inventory(adapter, candidates, categories, store=store,
        plan_ref=plan_ref if lane == "aya_e31" else None, resume=fit_audit)
    if fit_audit_only:
        return None
    fixtures.update(largest)
    if lane == "aya_e31":
        torch = adapter.torch
        torch.cuda.reset_peak_memory_stats()
        longest = fixtures["longest_fit_sequence"]
        try:
            _, reference = run_canonical(adapter, longest, categories, lane, True, smoke=True)
            peak = torch.cuda.max_memory_reserved()
            remaining = torch.cuda.get_device_properties(0).total_memory - peak
            attention = remaining >= 2 * 1024**3
            if attention:
                _, visual = run_canonical(adapter, longest, categories, lane, False, smoke=True)
                check(all(np.array_equal(v, reference[k]) for k, v in visual.items()), "Attention altered visual means")
            else:
                attention_reason = f"FIT attention reserve leaves {remaining / 1024**3:.3f} GiB"
        except torch.cuda.OutOfMemoryError:
            attention_reason = "FIT attention exceeded GPU memory"
        except ContractError as exc:
            if str(exc) != "Decoder attention is unavailable":
                raise
            attention_reason = str(exc)
        if attention_reason:
            torch.cuda.empty_cache()

    def verify_fixtures():
        observations = {}
        for name, request in fixtures.items():
            report, features = evaluate(request)
            if behavior and name in expected:
                check(report["options"] is None or report["options"] == expected[name], "B1 continuation IDs differ on L4")
            observations[name] = report
            if name in ("longest_fit_sequence", "max_fit_visual_tokens"):
                repeat, vectors = evaluate(request)
                check(report == repeat and set(features) == set(vectors)
                      and all(np.allclose(value, vectors[k], atol=adapter.config["repeat_atol"],
                                          rtol=adapter.config["repeat_rtol"]) for k, value in features.items()),
                      "L4 FIT repeat parity failed")
        return observations

    visual_backend, visual_parity, weight_offload = "native_eager", None, None
    try:
        observations = verify_fixtures()
    except adapter.torch.cuda.OutOfMemoryError:
        if lane != "aya_e31":
            raise
        observations = None
    if observations is None:
        attention = False
        attention_reason = "Native eager attention exceeded GPU memory during FIT smoke; testing CPU weight offload for visual features"
        adapter.torch.cuda.empty_cache()
        anchor = shortest
        report, native = evaluate(anchor)
        visual_backend = "eager_disk_weight_offload" if e31_disk_cache else "eager_cpu_weight_offload"
        tiers = (None,) if e31_disk_cache else (4, 6, 8)
        for target_gib in tiers:
            weight_offload = (adapter.enable_e31_disk_offload(e31_disk_cache) if e31_disk_cache
                              else adapter.enable_e31_weight_offload(target_gib * 1024**3))
            alternate_report, offloaded = evaluate(anchor)
            check(report == alternate_report and set(native) == set(offloaded)
                  and all(np.array_equal(value, offloaded[k]) for k, value in native.items()),
                  "Weight offload failed exact native FIT parity")
            visual_parity = {"key": anchor.key, "exact": True}
            emit(event="aya_e31_visual_fallback", visual_backend=visual_backend, attention_status="unavailable",
                 requested_offload_gib=target_gib, offloaded_parameter_bytes=weight_offload["parameter_bytes"])
            try:
                observations = verify_fixtures()
            except adapter.torch.cuda.OutOfMemoryError:
                emit(event="aya_e31_fit_memory_retry", requested_offload_gib=target_gib)
            else:
                break
            adapter.torch.cuda.empty_cache()
        check(observations is not None, f"Aya E31 still exceeds GPU memory with {visual_backend}")
    return dict(observations=observations, aya_fit_parity=parity, attention_status="ready" if attention else "unavailable",
                attention_reason=attention_reason, fit_inventory_size=len(candidates),
                fit_inventory_ref=audit_ref,
                visual_backend=visual_backend, visual_backend_parity=visual_parity, weight_offload=weight_offload,
                visual_reference_policy="bounded_same_prompt_panel" if behavior else None,
                peak_reserved_gib=adapter.torch.cuda.max_memory_reserved() / 1024**3)


def verify_chunk(store, ref, identity, expected_keys, expected_features=None):
    body = verify_output(store, ref, CHUNK_KIND, identity)
    rows = body["rows"]
    check([r["key"] for r in rows] == expected_keys, "Resumed chunk row keys differ")
    features = body["feature_rows"]
    if expected_features is not None:
        check(features == expected_features, "Resumed feature collection differs from planned sites")
    feature_ref = body.get("feature_ref")
    if feature_ref is not None:
        feature_body = verify_output(store, feature_ref, FEATURE_KIND, identity)
        check(feature_body["feature_rows"] == features, "Feature shard row mapping differs")
    for name, positions in features.items():
        check(sorted(set(positions)) == positions and all(0 <= i < len(rows) for i in positions),
              "Incorrect feature row mapping")
        values = store.array(feature_ref or ref, name+".npy", "<f4")
        check(values.ndim == 2 and len(values) == len(positions), "Resumed feature dimensions differ")
    return body


def run(root, plan_ref, lane, model, resume, *, cache, smoke_only=False, authorize_e36=False,
        fit_audit=None, fit_audit_only=False, fit_parity_only=False):
    check((lane.startswith("aya_") and model == "aya") or lane in ("e35", "e38"), "Invalid B2 worker/model pair")
    check(not (fit_audit or fit_audit_only) or lane == "aya_e31", "FIT inventory resume is only for Aya E31")
    check(not fit_parity_only or (lane == "aya_e31" and not fit_audit_only), "FIT parity diagnostic applies only to Aya E31")
    store, ref, plan, _ = load_plan(root, "b", plan_ref)
    schedule = {"aya_midpoint": "aya/midpoint", "aya_e31": "aya/e31", "aya_e23": "aya/e23"}
    if lane == "aya_encoder":
        check(authorize_e36 and plan["e36"]["aya_lane"] == "B2-3d" and plan["aya"]["status"] == "ready",
              "Aya E36 requires explicit authorization and the verified B1 recipe")
    else:
        check(plan["lanes"].get(schedule.get(lane, f"{lane}/{model}")) == "awaiting_l4_fit_smoke", "B1 lane is blocked")
    behavior = lane in ("e35", "e38")
    adapter = P5Adapter(model, store, plan, cache, large_gpu=lane == "aya_e31")
    fit, fit_targets = dataset_rows(store, plan["common"], ("FIT",))
    if fit_parity_only:
        report = check_fit_aya(adapter, store, plan, fit, diagnostic=True)
        diagnostic = publish_body(store, "track_b/plans/aya_e31_fit_parity", "p5_b2_aya_e31_fit_parity",
            dict(schema="phase5.b2.aya_e31_fit_parity.v1", plan_ref=ref, worker=lane, model=model,
                 scope="FIT", confirm_excluded=True, config_identity=fingerprint(adapter.config), **report),
            [ref, report["ref"], report["chunk"]])
        emit(event="aya_e31_fit_parity_diagnostic", **report)
        receipt("P5_B2_AYA_E31_FIT_PARITY_DIAGNOSTIC", diagnostic)
        return
    disk_cache = cache if lane == "aya_e31" and "L4" in adapter.torch.cuda.get_device_name(0) else None
    result = smoke(adapter, store, plan, lane, model, fit, fit_targets, e31_disk_cache=disk_cache,
                   plan_ref=ref, fit_audit=fit_audit, fit_audit_only=fit_audit_only)
    if fit_audit_only:
        return
    names = ("b2_run.py", "b2_adapter.py", "stage2.py")
    identity = dict(plan_ref=ref, plan_sha256=ref["sha256"], worker=lane, model=model,
                    source_sha256={n: file_sha256(Path(__file__).with_name(n)) for n in names},
                    config_identity=fingerprint(adapter.config), confirm_excluded=True)
    if lane == "aya_e31":
        gpu = adapter.torch.cuda.get_device_properties(0)
        identity["runtime_gpu"] = {"name": gpu.name, "total_memory": gpu.total_memory,
                                   "cuda": adapter.torch.version.cuda}
        identity["source_sha256"]["aya_setup.py"] = adapter.base.configuration["worker_sha256"]
    audit_ref = result["fit_inventory_ref"]
    smoke_ref = publish_body(store, f"track_b/plans/smoke_{lane}_{model}", "p5_b2_smoke",
                             {**identity, "schema": "phase5.b2.smoke.v1", "scope": "FIT", **result},
                             [ref] + ([audit_ref] if audit_ref is not None else []))
    receipt("P5_B2_SMOKE", smoke_ref)
    if smoke_only:
        return
    attention = result["attention_status"] == "ready"
    identity["attention_status"] = result["attention_status"]
    if lane == "aya_e31":
        identity["visual_backend"] = result["visual_backend"]
        identity["weight_offload"] = result["weight_offload"]
    roles = ("DEV-C", "SCREEN") if lane == "aya_midpoint" else ("SCREEN",)
    rows, targets = dataset_rows(store, plan["common"], roles)
    references = [ref, smoke_ref, plan["common"]["dataset"]]
    if behavior:
        groups = behavior_requests(plan, lane, rows | fit, targets | fit_targets)
    else:
        groups, extra = canonical_requests(store, plan, lane, rows | fit if lane == "aya_encoder" else rows)
        references.extend(extra)
    if model == "aya":
        references.append(plan["aya"]["value"]["features"])
    resume_map = {}
    for item in resume:
        body = verify_output(store, item, CHUNK_KIND, {**identity, "schema": "phase5.b2.chunk.v1"})
        key = body["component"], body["chunk"]
        check(key not in resume_map, "Duplicate resume chunk")
        resume_map[key] = item
    step = 256 if behavior else 32 if lane == "aya_encoder" else 128
    expected = {(c, j) for c, jobs in groups.items() for j in range(0, len(jobs), step)}
    check(set(resume_map) <= expected, "Unscheduled resume chunk")

    completed = {}
    for component, jobs in groups.items():
        check(jobs and len({tuple(x.key) for x in jobs}) == len(jobs), "Empty or duplicate B2 inventory")
        chunks = []
        namespace = "features" if not behavior or component == "neutral" else "outputs"
        area = "e35_neutral" if lane == "e35" and component == "neutral" else lane
        directory = f"track_b/{namespace}/b2/{area}/{model}/{component}"
        for j in range(0, len(jobs), step):
            started = monotonic()
            subset = jobs[j:j+step]
            keys = [job.key for job in subset]
            descriptor = dict(identity, schema="phase5.b2.chunk.v1", component=component, chunk=j,
                              row_inventory=fingerprint(keys))
            cached = resume_map.get((component, j))
            if cached is None:
                records, vectors, feature_rows = [], {}, {}
                for row_index, job in enumerate(subset):
                    if behavior:
                        record, features = run_behavior(adapter, job, plan["common"]["categories"])
                    else:
                        record, features = run_canonical(adapter, job, plan["common"]["categories"], lane, attention)
                    records.append(record)
                    for name, vector in features.items():
                        vectors.setdefault(name, []).append(vector)
                        feature_rows.setdefault(name, []).append(row_index)
                arrays = {k: np.stack(v).astype("<f4") for k, v in vectors.items()}
                feature_ref = None
                if behavior and arrays:
                    feature_ref = publish_body(store,
                        f"track_b/features/b2/{'e35_neutral' if lane == 'e35' else lane}/{model}/{component}/chunks",
                        FEATURE_KIND, {**descriptor, "feature_rows": feature_rows}, references, arrays)
                    arrays = {}
                cached = publish_body(store, directory+"/chunks", CHUNK_KIND,
                                      {**descriptor, "rows": records, "feature_rows": feature_rows,
                                       "feature_ref": feature_ref},
                                      references + ([feature_ref] if feature_ref else []), arrays)
            expected = {}
            for i, job in enumerate(subset):
                if behavior:
                    sites = (["pre_answer"] if job.category and job.condition == "image_caption" else [])
                    sites += ["visual"] if job.visual else []
                elif lane == "aya_encoder":
                    sites = ["encoder"]
                elif lane == "aya_e31":
                    names = ["visual_mean"]
                    if attention:
                        names.extend(["attention_from_last_caption", "attention_from_caption_mean"])
                    sites = [f"d{d}_{n}" for d, n in product(decoder_depths(len(adapter.blocks)), names)]
                else:
                    sites = [f"d{adapter.midpoint}_{n}" for n in ("last_caption", "caption_mean")]
                for site in sites:
                    expected.setdefault(site, []).append(i)
            verify_chunk(store, cached, descriptor, keys, expected)
            chunks.append(cached)
            emit(event="p5_b2_chunk", model=model, worker=lane, component=component, completed=j+len(subset),
                 total=len(jobs), reference=cached, resumed=(component, j) in resume_map,
                 rows_per_second=len(subset)/max(monotonic()-started,.001),
                 peak_reserved_gib=adapter.torch.cuda.max_memory_reserved() / 1024**3)
        completed[component] = publish_body(store, directory, "p5_b2_release",
            dict(identity, schema="phase5.b2.release.v1", component=component, smoke_ref=smoke_ref,
                 row_count=len(jobs), row_inventory=fingerprint([job.key for job in jobs]), chunks=chunks),
            references+chunks)
        receipt(f"P5_B2_RELEASE_{area.upper()}_{model.upper()}_{component.upper()}", completed[component])
    release = publish_body(store, f"track_b/plans/b2_release/{lane}/{model}", "p5_b2_release",
        dict(identity, schema="phase5.b2.release.v1", smoke_ref=smoke_ref, components=completed),
        references + list(completed.values()))
    receipt(f"P5_B2_RELEASE_{lane.upper()}_{model.upper()}", release)


def main():
    parser = cli(__doc__)
    parser.add_argument("--lane", choices=LANES, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--resume", type=__import__("json").loads, default=[])
    parser.add_argument("--cache", default="/content/p5-models")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--fit-audit", type=__import__("json").loads)
    parser.add_argument("--fit-audit-only", action="store_true")
    parser.add_argument("--fit-parity-only", action="store_true")
    parser.add_argument("--authorize-e36", action="store_true")
    args = parser.parse_args()
    run(args.phase1_root, args.plan, args.lane, args.model, args.resume, cache=args.cache,
        smoke_only=args.smoke_only, authorize_e36=args.authorize_e36, fit_audit=args.fit_audit,
        fit_audit_only=args.fit_audit_only, fit_parity_only=args.fit_parity_only)


if __name__ == "__main__":
    main()

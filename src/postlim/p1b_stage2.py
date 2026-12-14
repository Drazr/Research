"""Run P1 Part B SCREEN extraction with one shared scoring pass per caption view."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from src.common.contracts import LANGUAGES, ModelInput, fingerprint, require_sha256
from src.common.data import json_bytes, run_metadata
from src.common.storage import MARKER, phase1_root, publish, within
from src.models.registry import create_adapter
from src.stage3.artifacts import Store, array_bytes
from src.postlim.aya_setup import Aya, SOURCE_COMMIT, evidence as aya_evidence, read
from src.postlim.p1b_stage1 import DESIGN, MODELS, PLAN_KIND, POOLS, READY_KIND, check, sample_indices

REPO = Path(__file__).resolve().parents[2]
CHUNK_KIND = "p1b_screen_score_chunk"
RELEASE_KIND = "p1b_screen_score_release"
HEAD_ORDER = tuple((pool, lang) for pool in POOLS for lang in LANGUAGES)
CELLS = tuple((head, pool, source, target) for head, source in HEAD_ORDER
              for pool in POOLS for target in LANGUAGES)


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, ensure_ascii=False), flush=True)


def prepare_inputs(root, protocol, plan_ref, readiness_ref, model):
    store = Store(root, protocol, budget=64 * 1024**2)
    _, _, marker = store.marker(plan_ref, PLAN_KIND)
    store.dataset = marker["dataset_fingerprint"]
    plan = store.json(plan_ref, "body.json", PLAN_KIND)
    ready = store.json(readiness_ref, "body.json", READY_KIND)
    _, _, ready_marker = store.marker(readiness_ref, READY_KIND)
    check(plan["schema"] == "p1b.screen_protocol.v1" and plan["dataset_fingerprint"] == store.dataset
          and plan["identity"] == fingerprint({k: v for k, v in plan.items() if k != "identity"})
          and plan["design"] == dict(DESIGN, minimum_support=protocol["minimum_positive_and_negative"]["SCREEN"])
          and plan["categories"] == protocol["category_order"] and plan["primary"] == protocol["primary_categories"],
          "Incompatible P1B protocol")
    check(model in MODELS and ready["schema"] == "p1b.model_readiness.v1" and ready["model"] == model
          and ready["protocol"] == plan_ref and ready["protocol_identity"] == plan["identity"]
          and ready["dataset"] == plan["dataset"] and ready["confirm_excluded"] is True
          and ready_marker["model_fingerprint"] == fingerprint(ready["checkpoint_configuration"]),
          "Wrong model readiness or protocol")
    ids = plan["screen_ids"]
    check(len(ids) == len(set(ids)) == protocol["split_sizes"]["SCREEN"], "Wrong SCREEN size")
    expected = [(image, lang) for image in ids for lang in LANGUAGES]
    view_rows = plan["screen_views"]
    check([(r["image_id"], r["language"]) for r in view_rows] == expected, "Noncanonical SCREEN view order")
    records = {}
    for raw in store.rows(plan["dataset"], "records.jsonl"):
        if raw["split"] != "SCREEN":
            continue
        row = ModelInput(**raw)
        key = row.image_id, row.language
        check(key not in records, "Duplicate SCREEN caption")
        records[key] = row
    check(set(records) == set(expected), "Incomplete SCREEN caption inventory")
    for key, meta in zip(expected, view_rows):
        row = records[key]
        check(row.caption_id == meta["caption_id"] and row.image_sha256 == meta["image_sha256"]
              and sha256(row.caption_text.encode()).hexdigest() == meta["caption_sha256"], "SCREEN caption lineage changed")
    return store, plan, ready, records


class Heads:
    """Small in-memory adapter around the eight frozen affine readouts."""

    def __init__(self, store, plan, ready):
        heads = ready["heads"]
        check(set(heads) == set(POOLS) and all(set(heads[p]) == set(LANGUAGES) for p in POOLS),
              "Bad source head grid")
        arrays = []
        valid_masks = []
        primary = [plan["categories"].index(name) for name in plan["primary"]]
        widths = {heads[p][language]["width"] for p, language in HEAD_ORDER}
        check(len(widths) == 1, "Inconsistent midpoint width")
        self.width = widths.pop()
        for pool, source in HEAD_ORDER:
            item = heads[pool][source]
            candidate, scaler = item["candidate"], item["scaler"]
            if ready["model"] == "aya":
                kind = "postlim_aya_selected_head"
                body = store.json(candidate, "head.json", kind)
                check(item["kind"] == kind and body["scaler"] == scaler and body["pool"] == pool
                      and body["language"] == source and body["selected_C"] == item["C"]
                      and body["category_order"] == plan["categories"]
                      and body["feature_release"] == plan["aya"]["features"], "Wrong Aya head")
                with np.load(io.BytesIO(store.payload(candidate, "head.npz", kind)), allow_pickle=False) as members:
                    coef, intercept, valid = (members[k] for k in ("coefficients", "intercepts", "estimable"))
                stats_kind = "postlim_aya_fit_statistics"
                _, _, metadata = store.marker(scaler, stats_kind)
                _, _, head_metadata = store.marker(candidate, kind)
                model_id = ready["execution_identity"]["aya_configuration_fingerprint"]
                check(metadata["model_fingerprint"] == head_metadata["model_fingerprint"] == model_id
                      and metadata["upstream_artifacts"] == [body["feature_release"]]
                      and head_metadata["upstream_artifacts"] == [body["feature_release"], scaler],
                      "Wrong Aya scaler")
            else:
                kind = "stage3_candidate"
                body = store.json(candidate, "body.json", kind)
                selection = store.json(item["selection"], "body.json", "stage3_selection")
                check(item["kind"] == kind and body["statistics"] == scaler
                      and body["assignment_id"] == selection["assignment_id"] == "true"
                      and body["group_id"] == selection["group_id"] == item["group"]
                      and body["C"] == selection["selected_C"] == item["C"] and selection["selected"] == candidate,
                      "Wrong Stage 3 head or selection")
                coef = store.array(candidate, "coefficients.npy", "<f8", (25, self.width))
                intercept = store.array(candidate, "intercepts.npy", "<f8", (25,))
                valid = store.array(candidate, "estimable.npy", "|b1", (25,))
                stats_kind = "stage3_statistics"
                stats = store.json(scaler, "body.json", stats_kind)
                check(stats["center"] is True and stats["input_identity"] == item["stats_identity"],
                      "Wrong Stage 3 scaler")
            mean = store.array(scaler, "mean.npy", "<f8", (self.width,))
            variance = store.array(scaler, "variance.npy", "<f8", (self.width,))
            scale = store.array(scaler, "scale.npy", "<f8", (self.width,))
            check(item["center"] is True and np.all(variance >= 0)
                  and np.array_equal(scale, np.sqrt(np.where(variance <= 1e-12, 1., variance)))
                  and coef.dtype.str == intercept.dtype.str == "<f8"
                  and coef.shape == (25, self.width) and intercept.shape == valid.shape == (25,)
                  and valid.dtype == bool and np.all(valid[primary])
                  and np.isfinite(coef).all() and np.isfinite(intercept).all()
                  and not coef[~valid].any() and not intercept[~valid].any(), "Bad frozen probe arrays")
            arrays.append((coef, intercept, mean, scale))
            valid_masks.append(valid)
        self.arrays = arrays
        self.valid = np.stack(valid_masks)

    def score(self, raw):
        data = np.asarray(raw, dtype="<f8")
        check(data.ndim == 2 and data.shape[1] == self.width and np.isfinite(data).all(), "Invalid caption states")
        scores = np.stack([((data - mean) / scale) @ coef.T + intercept
                           for coef, intercept, mean, scale in self.arrays], axis=1)
        check(np.isfinite(scores).all() and not scores[:, ~self.valid].any(), "Invalid affine score or mask")
        return scores


class ScreenAdapter:
    """Reuse the pinned processors and capture caption states before final norm."""

    def __init__(self, root, ready):
        self.config = ready["checkpoint_configuration"]
        self.depth = ready["depth"]
        self.aya = ready["model"] == "aya"
        if self.aya:
            self.adapter = Aya(root, self.config["revision"])
            check(self.adapter.configuration == self.config and self.adapter.depth == self.depth
                  and fingerprint(self.config) == ready["execution_identity"]["aya_configuration_fingerprint"],
                  "Aya execution differs from the FIT/DEV-S run")
            self.block = self.adapter.block
            self.atol = self.rtol = 0
        else:
            self.adapter = create_adapter(ready["model"], self.config, root)
            check(self.adapter.describe_execution() == ready["execution_identity"]
                  and self.adapter.describe()["midpoint"] == self.depth, "Legacy model runtime or midpoint changed")
            self.block = self.adapter.blocks[self.depth - 1]
            self.atol, self.rtol = self.config["repeat_atol"], self.config["repeat_rtol"]

    def capture(self, row):
        check(row.split == "SCREEN", "Stage 2 authorizes SCREEN inference only")
        return self._capture_authorized(row)

    def _prepare_legacy(self, row):
        return self.adapter._prepare(row, condition="image_caption", purpose="preliminary_features")

    def _capture_authorized(self, row):
        vlm = self.adapter
        if self.aya:
            prompt = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": "Caption:\n" + row.caption_text}]}]
            rendered = vlm.processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=False)
            inputs = vlm.processor(text=[rendered], images=[vlm._image(row)], return_tensors="pt",
                                   text_kwargs={"add_special_tokens": False, "truncation": False, "padding": False})
            ids = inputs["input_ids"][0].tolist()
            check(len(ids) <= vlm.model.config.text_config.max_position_embeddings
                  and bool(inputs["attention_mask"].all()) and "pixel_values" in inputs,
                  "Unexpected Aya multimodal input")
            audit = aya_evidence(vlm.processor, rendered, row.caption_text, ids)
            positions, total = audit["positions"], audit["token_count"]
            token_hash = audit["ids_sha256"]
            inputs = inputs.to("cuda:0", dtype=vlm.torch.bfloat16)
        else:
            inputs, audit = self._prepare_legacy(row)
            positions, total = audit["caption_positions"], audit["token_count"]
            token_hash = audit["input_ids_sha256"]
        check(positions and positions == list(range(positions[0], positions[-1]+1))
              and 0 <= positions[0] <= positions[-1] < total, "Invalid caption positions")
        collected = []

        def hook(_block, _args, output):
            state = output[0] if isinstance(output, tuple) else output
            check(state.ndim == 3 and state.shape[:2] == (1, total), "Wrong midpoint sequence shape")
            collected.append(state[0, positions].detach())

        handle = self.block.register_forward_hook(hook)
        try:
            with vlm.torch.inference_mode():
                if self.aya:
                    vlm.model(**inputs, use_cache=False, logits_to_keep=1)
                else:
                    vlm.model(**inputs, use_cache=False, output_attentions=False, return_dict=True)
        finally:
            handle.remove()
        check(len(collected) == 1, "Expected a single midpoint hook")
        states = collected[0]
        anchor = vlm.torch.stack((states[-1], states.mean(0))).float().cpu().numpy()
        return states.float().cpu().numpy(), anchor, positions, token_hash


def tokenize_draws(image_id, count):
    if count < DESIGN["minimum_caption_tokens"]:
        return [], []
    choices = [sample_indices(image_id, count, draw) for draw in range(DESIGN["token_draws"])]
    positions = sorted({pos for pair in choices for indices in pair.values() for pos in indices})
    lookup = {pos: i for i, pos in enumerate(positions)}
    slots = [[[lookup[pos] for pos in pair[half]] for half in ("early", "late")] for pair in choices]
    return positions, slots


def score_view(adapter, heads, row, *, repeat=False, check_pair=False):
    states, canonical, positions, token_hash = adapter.capture(row)
    check(len(positions) == len(states) and canonical.shape == (2, heads.width), "Wrong caption state or anchor shape")
    selected, pairs = tokenize_draws(row.image_id, len(positions))
    anchors = heads.score(canonical)
    singletons = heads.score(states[selected])
    parity_error = None
    if repeat:
        again, second, second_positions, second_hash = adapter.capture(row)
        check(positions == second_positions and token_hash == second_hash
              and np.allclose(states, again, atol=adapter.atol, rtol=adapter.rtol)
              and np.allclose(canonical, second, atol=adapter.atol, rtol=adapter.rtol),
              "SCREEN repeat or caption alignment failed")
        check(np.allclose(anchors, heads.score(second), atol=1e-9, rtol=0),
              "SCREEN repeated anchor scores changed")
    if check_pair and pairs:
        chosen = np.asarray(pairs[0])
        pair_states = states[selected][chosen].astype("<f8").mean(axis=1)
        reference = heads.score(pair_states)
        derived = singletons[chosen].mean(axis=1)
        parity_error = float(np.max(np.abs(reference - derived)))
        check(np.allclose(reference, derived, atol=1e-10, rtol=1e-10), "Same-forward pair affine parity failed")
    info = {"image_id": row.image_id, "language": row.language, "caption_id": row.caption_id,
            "caption_tokens": len(positions), "token_ids_sha256": token_hash,
            "unique_positions": selected, "pair_slots": pairs, "eligible": bool(pairs)}
    return info, singletons, anchors, parity_error


def archive_routes(store, plan, ready, heads):
    """Read accepted Stage 4 blocks by the exact references already verified in Stage 1."""
    cached, rejected = {}, []
    for item in ready["anchor_reuse_candidates"]:
        ref = item["reference"]
        try:
            body = store.json(ref, "body.json", "stage4_prediction_block")
            block = body["block"]
            ids = [row["image_id"] for row in body["rows"]]
            views = [r for r in plan["screen_views"] if r["language"] == item["target_language"]]
            check(body["schema"] == "stage4.prediction.v1" and body["plan"] == plan["stage4_plan"]
                  and body["block_id"] == item["block_id"] and block["split"] == "SCREEN"
                  and block["owner"] == ready["model"] and fingerprint(body["rows"]) == item["rows_fingerprint"]
                  and [(r["image_id"], r["language"], r["caption_id"]) for r in body["rows"]]
                  == [(r["image_id"], r["language"], r["caption_id"]) for r in views], "Wrong cached anchor rows")
            n = len(block["routes"])
            logits = store.array(ref, "logits.npy", "<f8", (n, len(ids), 25))
            masks = store.array(ref, "estimable.npy", "|b1", (n, 25))
            accepted = {}
            for route in item["routes"]:
                src = route["head_pool"], route["source_language"]
                cell = (src[0], item["target_pool"], src[1], item["target_language"])
                slot = block["routes"].index({k: route[k] for k in ("route_id", "source_group")})
                fitted = ready["heads"][src[0]][src[1]]
                check(cell in CELLS and cell not in cached and cell not in accepted
                      and route["source_group"] == fitted["group"] and body["scalers"][slot] == fitted["scaler"]
                      and body["provenance"]["sources"][slot] == {k: fitted[k] for k in ("selection", "candidate", "C")}
                      and np.array_equal(masks[slot], heads.valid[HEAD_ORDER.index(src)])
                      and not logits[slot][:, ~masks[slot]].any(), "Wrong cached anchor head or estimability")
                accepted[cell] = ({"kind": "stage4", "reference": ref, "route_id": route["route_id"],
                                   "route_slot": slot, "rows_fingerprint": item["rows_fingerprint"]},
                                  dict(zip(ids, logits[slot])))
            cached.update(accepted)
        except (OSError, ValueError, KeyError, IndexError) as exc:
            rejected.append({"block_id": item["block_id"], "reason": str(exc)})
    return cached, rejected


def anchor_slice(cell, scored):
    head_pool, eval_pool, source, _ = cell
    return scored[POOLS.index(eval_pool), HEAD_ORDER.index((head_pool, source))]


def route_parity(cached, scored, images):
    route_map, errors = [], []
    for cell in CELLS:
        selected = {"kind": "fresh"}
        if cell in cached:
            spec, scores = cached[cell]
            maximum = max(float(np.max(np.abs(scores[i] - anchor_slice(cell, scored[i, cell[3]]))))
                          for i in images)
            accepted = maximum <= 1e-9
            errors.append({"cell": list(cell), "max_abs_logit_difference": maximum, "accepted": accepted})
            if accepted:
                selected = spec
        route_map.append({"cell": list(cell), **selected})
    return route_map, errors


def write(store, namespace, kind, body, files, refs, model_id):
    meta = run_metadata(kind, store.protocol, SOURCE_COMMIT, store.dataset, "persistent-drive")
    meta.update(model_fingerprint=model_id, upstream_artifacts=refs,
                worker_bundle_sha256=body["bundle_sha256"])
    folder = publish(store.root, f"{namespace}/{meta['run_id']}", meta, {"body.json": json_bytes(body), **files})
    return store.ref(folder / MARKER)


def existing(store, namespace):
    paths = list(within(store.root, namespace).glob("*/_COMPLETE.json"))
    check(len(paths) <= 1, "Conflicting completed attempts in " + namespace)
    return store.ref(paths[0]) if paths else None


def write_chunk(store, namespace, index, chunk, scored, routes, context, records, valid, parity=None):
    infos = [scored[i, lang][0] for i in chunk for lang in LANGUAGES]
    singleton = np.concatenate([scored[i, lang][1] for i in chunk for lang in LANGUAGES])
    fresh = [r["cell"] for r in routes if r["kind"] == "fresh"]
    anchor = np.empty((len(fresh), len(chunk), 25), dtype="<f8")
    for axis, cell in enumerate(fresh):
        anchor[axis] = np.stack([anchor_slice(cell, scored[i, cell[3]][2]) for i in chunk])
    body = dict(context, schema="p1b.screen_score_chunk.v1", chunk=index, image_ids=chunk,
                rows=infos, fresh_cells=fresh, parity=parity)
    validate_chunk(body, index, chunk, context, routes, records, valid, singleton, anchor)
    return write(store, namespace, CHUNK_KIND, body,
                 {"singletons.npy": array_bytes(singleton), "fresh_anchors.npy": array_bytes(anchor)},
                 [context["plan"], context["readiness"]], context["model_fingerprint"])


def validate_chunk(body, index, images, context, routes, records, valid, single, anchor):
    check(body["schema"] == "p1b.screen_score_chunk.v1" and body["chunk"] == index
          and body["image_ids"] == images and all(body.get(k) == v for k, v in context.items()),
          "Wrong score chunk or run identity")
    expected = [records[i, lang] for i in images for lang in LANGUAGES]
    check(len(body["rows"]) == len(expected), "Wrong chunk row count")
    tokens = 0
    for meta, row in zip(body["rows"], expected):
        check([meta["image_id"], meta["language"], meta["caption_id"]] == list(row.row_key)
              and type(meta["caption_tokens"]) is int and meta["caption_tokens"] > 0, "Wrong scored caption")
        require_sha256(meta["token_ids_sha256"])
        positions, pairs = tokenize_draws(row.image_id, meta["caption_tokens"])
        check(meta["unique_positions"] == positions and meta["pair_slots"] == pairs and meta["eligible"] == bool(pairs),
              "Changed caption sampling or eligibility")
        tokens += len(positions)
    check(single.dtype.str == "<f8" and single.shape == (tokens, len(HEAD_ORDER), 25)
          and np.isfinite(single).all() and not single[:, ~valid].any(), "Invalid singleton logits")
    fresh = [r["cell"] for r in routes if r["kind"] == "fresh"]
    check(body["fresh_cells"] == fresh, "Changed fresh anchor inventory")
    check(anchor.dtype.str == "<f8" and anchor.shape == (len(fresh), len(images), 25)
          and np.isfinite(anchor).all(), "Invalid fresh anchor logits")
    for i, cell in enumerate(fresh):
        mask = valid[HEAD_ORDER.index((cell[0], cell[2]))]
        check(not anchor[i, :, ~mask].any(), "Masked anchor logits must be empty padding")


def verify_chunk(store, reference, index, images, context, routes, records, valid):
    body = store.json(reference, "body.json", CHUNK_KIND)
    single = store.array(reference, "singletons.npy", "<f8")
    anchor = store.array(reference, "fresh_anchors.npy", "<f8")
    validate_chunk(body, index, images, context, routes, records, valid, single, anchor)
    return body


def scored_chunk(adapter, heads, images, records, *, parity=False):
    scored, checks = {}, []
    checked, paired = set(), set()
    for image in images:
        for lang in LANGUAGES:
            repeat = parity and lang not in checked
            info, single, anchor, error = score_view(adapter, heads, records[image, lang],
                                                     repeat=repeat, check_pair=parity and lang not in paired)
            scored[image, lang] = info, single, anchor
            if repeat or error is not None:
                checks.append({"image_id": image, "language": lang, "repeat": repeat, "max_abs_pair_error": error})
            if repeat:
                checked.add(lang)
            if error is not None:
                paired.add(lang)
    if parity:
        check(paired, "Parity cohort contains no eligible caption for affine pair check")
    return scored, checks


def read_parity(store, reference, base, images, ready, records, valid):
    body = store.json(reference, "body.json", CHUNK_KIND)
    parity = body["parity"]
    routes = parity["routes"]
    check(parity["status"] == "passed" and parity["images"] == images
          and [tuple(r["cell"]) for r in routes] == list(CELLS)
          and {x["language"] for x in parity["repeat_checks"] if x["repeat"]} == set(LANGUAGES)
          and any(x["max_abs_pair_error"] is not None for x in parity["repeat_checks"]),
          "Incomplete parity receipt")
    allowed = {(tuple(r["cell"])): r for r in routes}
    errors = {tuple(item["cell"]): item for item in parity["cache_checks"]}
    candidate_refs = {(tuple((r["head_pool"], b["target_pool"], r["source_language"], b["target_language"]))):
                      (b["reference"], r["route_id"])
                      for b in ready["anchor_reuse_candidates"] for r in b["routes"]}
    for cell, value in allowed.items():
        if value["kind"] == "stage4":
            check((value["reference"], value["route_id"]) == candidate_refs.get(cell)
                  and errors.get(cell, {}).get("accepted") is True
                  and errors[cell]["max_abs_logit_difference"] <= 1e-9, "Unverified reused anchor")
        else:
            check(value["kind"] == "fresh", "Invalid anchor source")
    identity = fingerprint({"base": base, "parity": parity})
    context = dict(base, run_identity=identity)
    body = verify_chunk(store, reference, 0, images, context, routes, records, valid)
    return body, context, routes


def extract(root, protocol, plan_ref, readiness_ref, model, bundle_sha256):
    require_sha256(bundle_sha256)
    store, plan, ready, records = prepare_inputs(root, protocol, plan_ref, readiness_ref, model)
    heads = Heads(store, plan, ready)
    model_id = fingerprint(ready["execution_identity"])
    base = {"plan": plan_ref, "readiness": readiness_ref, "model": model, "model_fingerprint": model_id,
            "bundle_sha256": bundle_sha256, "screen_inventory": fingerprint(plan["screen_views"])}
    area = f"predictions/postlim/p1b/{model}/{fingerprint(base)[:16]}"
    parity_images = sorted(plan["screen_ids"], key=lambda i: sha256(f"p1b-parity-v1|{i}".encode()).digest())[:8]
    other = [i for i in plan["screen_ids"] if i not in set(parity_images)]
    batches = [parity_images] + [other[i:i+32] for i in range(0, len(other), 32)]
    adapter = None
    parity_ref = existing(store, area + "/parity")
    emit("p1b_preflight_passed", model=model, screen_views=len(records), heads=len(HEAD_ORDER))
    if parity_ref is None:
        cached, rejected = archive_routes(store, plan, ready, heads)
        adapter = ScreenAdapter(root, ready)
        scored, repeat = scored_chunk(adapter, heads, parity_images, records, parity=True)
        routes, errors = route_parity(cached, {k: v[2] for k, v in scored.items()}, parity_images)
        parity = {"status": "passed", "images": parity_images, "routes": routes, "cache_checks": errors,
                  "cache_block_errors": ready["anchor_unavailable"] + rejected, "repeat_checks": repeat}
        context = dict(base, run_identity=fingerprint({"base": base, "parity": parity}))
        parity_ref = write_chunk(store, area + "/parity", 0, parity_images, scored, routes,
                                 context, records, heads.valid, parity)
    body, context, routes = read_parity(store, parity_ref, base, parity_images, ready, records, heads.valid)
    emit("p1b_parity_passed", model=model, reused_routes=sum(r["kind"] == "stage4" for r in routes),
         reference=parity_ref)
    chunks = [parity_ref]
    rows = list(body["rows"])
    for index, images in enumerate(batches[1:], start=1):
        namespace = f"{area}/{context['run_identity'][:16]}/chunks/{index:04d}"
        reference = existing(store, namespace)
        if reference is None:
            if adapter is None:
                adapter = ScreenAdapter(root, ready)
            scored, _ = scored_chunk(adapter, heads, images, records)
            reference = write_chunk(store, namespace, index, images, scored, routes, context, records, heads.valid)
        checked = verify_chunk(store, reference, index, images, context, routes, records, heads.valid)
        chunks.append(reference)
        rows.extend(checked["rows"])
        emit("p1b_chunk_complete", model=model, chunk=index, rows_complete=len(rows), total=len(records),
             reference=reference)
    by_key = {(r["image_id"], r["language"]): r for r in rows}
    check(len(rows) == len(by_key) == len(records) and set(by_key) == set(records), "Incomplete model release")
    lengths = [{"image_id": i, "language": l, "caption_id": by_key[i,l]["caption_id"],
                "caption_tokens": by_key[i,l]["caption_tokens"], "eligible": by_key[i,l]["eligible"]}
               for i in plan["screen_ids"] for l in LANGUAGES]
    release = dict(context, schema="p1b.screen_score_release.v1", screen_ids=plan["screen_ids"],
                   token_counts=lengths, chunks=chunks, parity=parity_ref, row_count=len(rows),
                   route_map=routes, head_order=[list(x) for x in HEAD_ORDER], estimable=heads.valid.tolist(),
                   confirm_excluded=True)
    namespace = f"{area}/{context['run_identity'][:16]}/indexes"
    result = existing(store, namespace)
    if result is None:
        upstream = [plan_ref, readiness_ref, *chunks, *[r["reference"] for r in routes if r["kind"] == "stage4"]]
        result = write(store, namespace, RELEASE_KIND, release, {}, upstream, model_id)
    check(store.json(result, "body.json", RELEASE_KIND) == release, "Release readback changed")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase1-root", required=True)
    cli.add_argument("--plan", required=True, type=json.loads)
    cli.add_argument("--readiness", required=True, type=json.loads)
    cli.add_argument("--model", required=True, choices=MODELS)
    cli.add_argument("--bundle-sha256", required=True)
    args = cli.parse_args()
    result = extract(phase1_root(args.phase1_root), read(REPO / "configs/protocol.json"),
                     args.plan, args.readiness, args.model, args.bundle_sha256)
    print("P1B_SCREEN =", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

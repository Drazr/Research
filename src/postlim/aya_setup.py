"""Aya Vision combined-input FIT/DEV-S features and frozen readouts for post-prelim P1."""
import argparse
from dataclasses import replace
import io
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import platform
import re
from unicodedata import category

import numpy as np

from src.common.contracts import LANGUAGES, ContractError, ModelInput, TargetRecord, fingerprint
from src.common.data import json_bytes, read_jsonl, run_metadata
from src.common.storage import MARKER, file_sha256, phase1_root, publish, verify, within
from src.models.spans import caption_positions

REPO = Path(__file__).resolve().parents[2]
MODEL = "CohereLabs/aya-vision-8b"
POOLS = ("last_caption", "caption_mean")
ROLES = ("FIT", "DEV-S")
C_GRID = (0.01, 0.1, 1.0, 10.0)
SOURCE_COMMIT = "0656bc5968dd2e2b2b10bbe10cee4236a18a9d09"
CHUNK_ROWS = 256


def check(ok, message):
    if not ok:
        raise ContractError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ref(root, marker):
    return {"path": marker.relative_to(root).as_posix(), "sha256": file_sha256(marker)}


def resolve(root, item):
    check(set(item) == {"path", "sha256"}, "Expected explicit path/hash reference")
    marker = within(root, item["path"])
    check(marker.name == MARKER and file_sha256(marker) == item["sha256"], "Bad completion reference")
    return marker


def open_dataset(root, manifest, protocol):
    """Reuse the verified dataset marker and metadata, without reopening unused images."""
    marker = Path(manifest)
    marker = marker.resolve() if marker.is_absolute() else within(root, manifest)
    marker.relative_to(root)
    check(marker.name == MARKER, "Expected dataset completion marker")
    meta = verify(marker.parent, expected={"kind": "stage1_dataset",
                                          "protocol_fingerprint": fingerprint(protocol)})
    header = read(marker.parent / "dataset.json")
    validation = read(marker.parent / "validation.json")
    dataset = meta["dataset_fingerprint"]
    check(header["dataset_fingerprint"] == validation["dataset_fingerprint"] == dataset
          and header["category_order"] == protocol["category_order"]
          and validation["status"] == "passed"
          and validation["checks"] and all(v is True for v in validation["checks"].values()),
          "Incompatible dataset provenance")
    splits = read(marker.parent / "splits.json")
    target_rows = [TargetRecord(t["image_id"], t["split"], tuple(t["values"]))
                   for t in read_jsonl(marker.parent / "targets.jsonl") if t["split"] in ROLES]
    targets = {t.image_id: t for t in target_rows}
    check(len(target_rows) == len(targets), "Duplicate target row")
    rows = {role: sorted((ModelInput(**r) for r in read_jsonl(marker.parent / "records.jsonl")
                          if r["split"] == role), key=lambda r: (r.image_id, LANGUAGES.index(r.language)))
            for role in ROLES}
    for role in ROLES:
        ids = set(splits[role])
        check(len(ids) == protocol["split_sizes"][role] and ids == {t.image_id for t in targets.values()
                                                                  if t.split == role},
              "Incorrect frozen split population")
        expected = [(iid, language) for iid in sorted(ids) for language in LANGUAGES]
        check([(r.image_id, r.language) for r in rows[role]] == expected, "Wrong image/language grid")
        for start in range(0, len(expected), len(LANGUAGES)):
            group = rows[role][start:start + len(LANGUAGES)]
            check(len({(r.image_path, r.image_sha256) for r in group}) == 1, "Image identities differ")
    return ref(root, marker), dataset, rows, targets


def identity(row):
    return [row.split, *row.row_key]


def save(root, namespace, kind, protocol, dataset, model, upstream, packages, files, *, fixed_path=False):
    meta = run_metadata(kind, protocol, SOURCE_COMMIT, dataset, "persistent-drive")
    meta.update(model_fingerprint=model, upstream_artifacts=upstream,
                worker_sha256=file_sha256(Path(__file__)),
                software_versions={"python": platform.python_version(), **{p: version(p) for p in packages}})
    directory = publish(root, namespace if fixed_path else f"{namespace}/{meta['run_id']}", meta, files)
    return ref(root, directory / MARKER)


def evidence(processor, rendered, caption, ids):
    """Reconstruct the processor's image expansion and match the full ID stream."""
    tok = processor.tokenizer
    check(tok.is_fast and rendered.count("<image>") == 1 and rendered.count(caption) == 1,
          "Require a fast tokenizer and one image/caption in the rendered prompt")
    check(rendered.index("<image>") < rendered.index(caption), "Image must precede caption")
    per_tile = (processor.img_size // processor.patch_size) ** 2
    image_id = processor.image_token_id
    count = ids.count(image_id)
    check(per_tile > 0 and count > 0 and count % per_tile == 0, "Unexpected Aya image patch count")
    expanded = rendered.replace("<image>", processor._prompt_split_image(count // per_tile), 1)
    exact = tok(expanded, add_special_tokens=False, return_offsets_mapping=True)
    check(exact["input_ids"] == ids, "Cannot authenticate Aya's expanded token sequence")
    specials = set(tok.all_special_ids)
    image_positions = [i for i, token in enumerate(ids) if token == image_id]
    positions = caption_positions(expanded, caption, exact["offset_mapping"],
                                  [i in specials for i in ids], image_positions)
    check(max(image_positions) < positions[0], "Image expansion overlaps the caption")
    return {"positions": positions, "token_count": len(ids),
            "ids_sha256": fingerprint(ids), "vision_tiles": count // per_tile}


class Aya:
    def __init__(self, root, revision, *, large_gpu=False):
        import torch
        from transformers import AutoProcessor, AyaVisionForConditionalGeneration

        check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Select a CUDA runtime with BF16")
        if large_gpu:
            check("L4" in torch.cuda.get_device_name(0)
                  or torch.cuda.get_device_properties(0).total_memory >= 38 * 1024**3,
                  "Aya E31 requires an L4 or a 40 GB or larger CUDA GPU")
        else:
            check("L4" in torch.cuda.get_device_name(0), "Select an L4 runtime with BF16 support")
        self.root = root
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=revision,
                                                        trust_remote_code=False, use_fast=True)
        self.model = AyaVisionForConditionalGeneration.from_pretrained(
            MODEL, revision=revision, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="eager", use_safetensors=True, trust_remote_code=False)
        self.model.eval().requires_grad_(False)
        blocks = self.model.get_decoder().layers
        self.depth = (len(blocks) + 1) // 2
        self.block = blocks[self.depth - 1]
        self.width = self.model.config.text_config.hidden_size
        self.configuration = {
            "checkpoint": MODEL, "revision": revision, "condition": "image_caption",
            "depth": self.depth, "decoder_blocks": len(blocks), "width": self.width,
            "dtype": "bfloat16", "attention": "eager", "pool_arithmetic": "BF16 then float32",
            "template_sha256": fingerprint(self.processor.chat_template),
            "image_processor": fingerprint(self.processor.image_processor.to_dict()),
            "processor_class": type(self.processor).__name__,
            "instruction": "Caption:\n", "generation_prompt": False, "truncation": False,
            "device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "versions": {p: version(p) for p in GPU_PACKAGES},
            "worker_sha256": file_sha256(Path(__file__)),
            "support_code_commit": SOURCE_COMMIT,
        }
        self.cached_image = None

    def _image(self, row):
        from PIL import Image

        key = (row.image_path, row.image_sha256)
        if self.cached_image is None or self.cached_image[0] != key:
            raw = within(self.root, row.image_path).read_bytes()
            check(sha256(raw).hexdigest() == row.image_sha256, "Image checksum mismatch")
            with Image.open(io.BytesIO(raw)) as image:
                self.cached_image = (key, image.convert("RGB"))
        return self.cached_image[1]

    def pools(self, row, return_states=False):
        check(row.split in ROLES, "Aya preparation opens FIT and DEV-S images only")
        prompt = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": "Caption:\n" + row.caption_text}]}]
        rendered = self.processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=False)
        inputs = self.processor(text=[rendered], images=[self._image(row)], return_tensors="pt",
                                text_kwargs={"add_special_tokens": False, "truncation": False, "padding": False})
        ids = inputs["input_ids"][0].tolist()
        check(len(ids) <= self.model.config.text_config.max_position_embeddings,
              "Caption exceeds the configured context limit")
        check(bool(inputs["attention_mask"].all()) and "pixel_values" in inputs, "Unexpected multimodal input")
        audit = evidence(self.processor, rendered, row.caption_text, ids)
        captured = []

        def hook(_module, _args, output):
            state = output[0] if isinstance(output, tuple) else output
            check(tuple(state.shape) == (1, len(ids), self.width), "Unexpected midpoint decoder shape")
            captured.append(state[0, audit["positions"]].detach())

        handle = self.block.register_forward_hook(hook)
        try:
            inputs = inputs.to("cuda:0", dtype=self.torch.bfloat16)
            with self.torch.inference_mode():
                self.model(**inputs, use_cache=False, logits_to_keep=1)
        finally:
            handle.remove()
        check(len(captured) == 1, "Expected exactly one midpoint decoder hook call")
        states = captured[0]
        pools = self.torch.stack((states[-1], states.mean(0))).float().cpu().numpy()
        check(np.isfinite(pools).all(), "Nonfinite Aya feature")
        audit["caption_tokens"] = len(audit["positions"])
        return pools, audit, states if return_states else None


GPU_PACKAGES = ("torch", "torchvision", "transformers", "huggingface-hub", "tokenizers",
                "safetensors", "accelerate", "numpy", "Pillow")
CPU_PACKAGES = ("numpy", "scipy", "scikit-learn")


def smoke(adapter, rows):
    """Check short and terminal-punctuation FIT fixtures in each language twice."""
    samples = []
    for language in LANGUAGES:
        choices = sorted((r for r in rows if r.language == language),
                         key=lambda r: (len(r.caption_text), r.image_id))
        check(len(choices) >= 2, f"Need two source FIT captions for the {language} smoke test")
        short = choices[0]
        punctuated = next((r for r in choices[1:] if category(r.caption_text.rstrip()[-1]).startswith("P")), None)
        fixture = "released_terminal_punctuation"
        if punctuated is None:
            source = choices[1]
            punctuated = replace(source, caption_id=source.caption_id + ":smoke-terminal-punctuation",
                                 caption_text=source.caption_text.rstrip() + ".")
            fixture = "appended_terminal_punctuation_smoke_only"
        for row, label in ((short, "released_short_caption"), (punctuated, fixture)):
            a, audit, states = adapter.pools(row, return_states=True)
            b, second, _ = adapter.pools(row)
            check(audit == second and np.array_equal(a, b), "Aya extraction repeat differs on FIT fixture")
            independent_mean = states.float().mean(0).to(states.dtype).float().cpu().numpy()
            check(np.allclose(a[1], independent_mean, atol=0.015625, rtol=0.008)
                  and np.array_equal(a[0], states[-1].float().cpu().numpy()), "Caption pool parity failed")
            samples.append({"row": identity(row), "fixture": label, **audit})
    return {"status": "passed", "rows": samples,
            "peak_gpu_bytes": adapter.torch.cuda.max_memory_allocated()}


def array_bytes(array):
    payload = io.BytesIO()
    np.save(payload, array, allow_pickle=False)
    return payload.getvalue()


def feature_chunk(folder, chunk_rows, width):
    index = read(folder / "rows.json")
    check([r["key"] for r in index] == [identity(r) for r in chunk_rows], "Chunk row order differs")
    check(all(type(r["caption_tokens"]) is int and r["caption_tokens"] > 0 for r in index),
          "Chunk lacks caption token counts")
    features = np.load(folder / "features.npy", allow_pickle=False)
    check(features.dtype == np.dtype("<f4") and features.shape == (len(index), len(POOLS), width)
          and np.isfinite(features).all(), "Invalid feature chunk")
    return features


def cached_chunk(root, namespace, kind, model):
    """Find at most one previously completed unit in the exact input namespace."""
    return existing_unit(list(within(root, namespace).glob("*/_COMPLETE.json")), kind, model)


def existing_unit(paths, kind, model):
    check(len(paths) <= 1, "Conflicting completed units; use one runtime for this Aya lane")
    if paths:
        verify(paths[0].parent, expected={"kind": kind, "model_fingerprint": model})
        return paths[0]
    return None


def extract(root, dataset_marker, protocol, revision):
    from huggingface_hub import HfApi
    from src.common.storage import new_run_id

    dataset_ref, dataset, rows, _ = open_dataset(root, dataset_marker, protocol)
    if not revision:
        revision = HfApi().model_info(MODEL).sha
    check(isinstance(revision, str) and re.fullmatch("[0-9a-f]{40}", revision), "Aya revision must be a Hub commit SHA")
    print("AYA_REVISION =", repr(revision), flush=True)
    adapter = Aya(root, revision)
    model = fingerprint(adapter.configuration)
    run = fingerprint({"dataset": dataset_ref, "model": model, "chunk_rows": CHUNK_ROWS})
    area = f"features/aya_{model[:12]}_{run[:12]}"
    full = cached_chunk(root, area + "/indexes", "postlim_aya_features", model)
    if full:
        return ref(root, full)

    passed = smoke(adapter, rows["FIT"])
    print(json.dumps({"event": "smoke_passed", "report": passed}), flush=True)
    attempt = new_run_id()
    chunks = {split: [] for split in ROLES}
    for split in ROLES:
        for offset in range(0, len(rows[split]), CHUNK_ROWS):
            batch = rows[split][offset:offset + CHUNK_ROWS]
            chunk_path = f"{split}/image_caption/{split}_{offset // CHUNK_ROWS:04d}"
            namespace = f"{area}/{attempt}/{chunk_path}"
            paths = list(within(root, area).glob(f"*/{chunk_path}/{MARKER}"))
            marker = existing_unit(paths, "postlim_aya_feature_chunk", model)
            if marker:
                feature_chunk(marker.parent, batch, adapter.width)
                item = ref(root, marker)
            else:
                features = np.empty((len(batch), len(POOLS), adapter.width), dtype="<f4")
                row_index = []
                for i, row in enumerate(batch):
                    try:
                        features[i], audit, _ = adapter.pools(row)
                    except Exception as exc:
                        raise RuntimeError(f"Aya extraction blocked on {identity(row)}") from exc
                    row_index.append({"key": identity(row), "caption_tokens": audit["caption_tokens"]})
                item = save(root, namespace, "postlim_aya_feature_chunk", protocol, dataset, model, [dataset_ref],
                            GPU_PACKAGES, {"features.npy": array_bytes(features), "rows.json": json_bytes(row_index)},
                            fixed_path=True)
            chunks[split].append(item)
            print(json.dumps({"event": "feature_chunk_complete", "split": split,
                              "rows_complete": offset + len(batch), "total": len(rows[split])}), flush=True)
    body = {"dataset": dataset_ref, "model": model, "configuration": adapter.configuration,
            "pools": list(POOLS), "chunks": chunks, "chunk_rows": CHUNK_ROWS, "smoke": passed}
    return save(root, area + "/indexes", "postlim_aya_features", protocol, dataset, model, [dataset_ref],
                GPU_PACKAGES, {"release.json": json_bytes(body)})


def verify_published_head(folder, stats, dev, dev_y, dev_known, primary, language, expected_score):
    from src.stage3.engine import metrics, transform

    with np.load(folder / "head.npz", allow_pickle=False) as b:
        logits = transform(dev, stats) @ b["coefficients"].T + b["intercepts"]
        report = metrics(logits, dev_y, dev_known, b["estimable"], [language] * len(dev), primary)
    check(abs(report["selection_score"] - expected_score) <= 1e-12, "Selected head readback mismatch")


def fit_group(root, fit_id, protocol, dataset, model, feature_ref, pool, language, x, y, known, primary):
    from src.stage3.engine import choose, fit_heads, metrics, statistics, transform

    fit, dev = x
    fit_y, dev_y = y
    fit_known, dev_known = known
    group = fingerprint({"pool": pool, "language": language})[:16]
    namespace = f"checkpoints/{fit_id}/{group}"
    stats_path = f"cache/{fit_id}/preprocessing/{group}"
    stat_marker = cached_chunk(root, stats_path, "postlim_aya_fit_statistics", model)
    weights = np.ones(len(fit), dtype="f8")
    if stat_marker is None:
        stats = statistics(fit, weights)
        stat_ref = save(root, stats_path, "postlim_aya_fit_statistics", protocol, dataset, model, [feature_ref],
                        CPU_PACKAGES, {k + ".npy": array_bytes(stats[k]) for k in ("mean", "scale", "variance")})
        stat_marker = within(root, stat_ref["path"])
    else:
        stat_ref = ref(root, stat_marker)
    stats = {k: np.load(stat_marker.parent / (k + ".npy"), allow_pickle=False)
             for k in ("mean", "scale", "variance")}
    stats["center"] = True
    check(all(stats[k].shape == (fit.shape[1],) and np.isfinite(stats[k]).all()
              for k in ("mean", "scale", "variance"))
          and np.all(stats["variance"] >= 0)
          and np.array_equal(stats["scale"], np.where(stats["variance"] <= 1e-12, 1, np.sqrt(stats["variance"]))),
          "Invalid FIT statistics")
    marker = cached_chunk(root, namespace, "postlim_aya_selected_head", model)
    if marker:
        body = read(marker.parent / "head.json")
        check(body["feature_release"] == feature_ref and body["scaler"] == stat_ref
              and body["pool"] == pool and body["language"] == language,
              "Cached selected head identities differ")
        check(body["selected_C"] == choose(body["DEV-S_scores"]), "Cached C selection differs")
        verify_published_head(marker.parent, stats, dev, dev_y, dev_known, primary, language,
                              body["DEV-S_scores"][str(body["selected_C"])])
        return ref(root, marker)

    fit, scaled_dev = transform(fit, stats), transform(dev, stats)
    candidates, scores, records = {}, {}, {}
    for c in C_GRID:
        coef, intercepts, estimable, records[str(c)] = fit_heads(fit, fit_y, fit_known, weights, c)
        result = metrics(scaled_dev @ coef.T + intercepts, dev_y, dev_known,
                         estimable, [language] * len(dev), primary)
        scores[str(c)] = result["selection_score"]
        candidates[c] = coef, intercepts, estimable
        print(json.dumps({"event": "candidate_scored", "pool": pool, "language": language,
                          "C": c, "DEV-S_AUROC": scores[str(c)]}), flush=True)
    selected = choose(scores)
    coef, intercepts, estimable = candidates[selected]
    payload = io.BytesIO()
    np.savez(payload, coefficients=coef, intercepts=intercepts, estimable=estimable)
    body = {"feature_release": feature_ref, "pool": pool, "language": language,
            "scaler": stat_ref, "scaler_policy": "source FIT; centered population variance", "selected_C": selected,
            "DEV-S_scores": scores, "convergence": records, "category_order": protocol["category_order"]}
    item = save(root, namespace, "postlim_aya_selected_head", protocol, dataset, model, [feature_ref, stat_ref],
                CPU_PACKAGES, {"head.json": json_bytes(body), "head.npz": payload.getvalue()})
    verify_published_head(within(root, item["path"]).parent, stats, dev, dev_y, dev_known, primary,
                          language, scores[str(selected)])
    return item


def fit_probes(root, feature_ref, protocol):
    marker = resolve(root, feature_ref)
    meta = verify(marker.parent, expected={"kind": "postlim_aya_features",
                                           "protocol_fingerprint": fingerprint(protocol)})
    release = read(marker.parent / "release.json")
    model = meta["model_fingerprint"]
    cfg = release["configuration"]
    check(model == release["model"] == fingerprint(cfg) and cfg["checkpoint"] == MODEL
          and cfg["condition"] == "image_caption" and cfg["depth"] == (cfg["decoder_blocks"] + 1) // 2
          and release["smoke"]["status"] == "passed" and set(release["chunks"]) == set(ROLES)
          and release["pools"] == list(POOLS) and release["chunk_rows"] == CHUNK_ROWS,
          "Incompatible Aya feature release")
    dataset_ref = release["dataset"]
    resolve(root, dataset_ref)
    _, dataset, rows, targets = open_dataset(root, dataset_ref["path"], protocol)
    check(dataset == meta["dataset_fingerprint"], "Feature and target dataset differ")
    primary = [protocol["category_order"].index(c) for c in protocol["primary_categories"]]
    arrays = {}
    values, masks = {}, {}
    for split in ROLES:
        expected = [rows[split][i:i + CHUNK_ROWS] for i in range(0, len(rows[split]), CHUNK_ROWS)]
        check(len(expected) == len(release["chunks"][split]), "Wrong chunk inventory")
        loaded = []
        for chunk_ref, chunk_rows in zip(release["chunks"][split], expected):
            p = resolve(root, chunk_ref)
            verify(p.parent, expected={"kind": "postlim_aya_feature_chunk", "model_fingerprint": model,
                                       "dataset_fingerprint": dataset, "upstream_artifacts": [dataset_ref]})
            loaded.append(feature_chunk(p.parent, chunk_rows, cfg["width"]))
        arrays[split] = np.concatenate(loaded, axis=0)
        cells = [targets[row.image_id].values for row in rows[split]]
        values[split] = np.asarray([[0 if v is None else v for v in r] for r in cells], dtype="f8")
        masks[split] = np.asarray([[v is not None for v in r] for r in cells], dtype=bool)
    run = fingerprint({"features": feature_ref, "worker": file_sha256(Path(__file__)),
                       "versions": {package: version(package) for package in CPU_PACKAGES}})
    fit_id = f"aya_{run[:16]}"
    heads = {}
    for pool_index, pool in enumerate(POOLS):
        heads[pool] = {}
        for language in LANGUAGES:
            selectors = {s: np.array([r.language == language for r in rows[s]]) for s in ROLES}
            x = tuple(arrays[s][selectors[s], pool_index, :] for s in ROLES)
            y = tuple(values[s][selectors[s]] for s in ROLES)
            known = tuple(masks[s][selectors[s]] for s in ROLES)
            for split, labels, mask in zip(ROLES, y, known):
                minimum = protocol["minimum_positive_and_negative"][split]
                pos = (labels * mask).sum(0)[primary]
                neg = ((1 - labels) * mask).sum(0)[primary]
                check(np.all(pos >= minimum) and np.all(neg >= minimum), f"Insufficient {split} primary support")
            heads[pool][language] = fit_group(root, fit_id, protocol, dataset, model, feature_ref,
                                              pool, language, x, y, known, primary)
            print(json.dumps({"event": "head_verified", "pool": pool, "language": language,
                              "reference": heads[pool][language]}), flush=True)
    selections = f"checkpoints/{fit_id}/selections"
    existing = cached_chunk(root, selections, "postlim_aya_heads", model)
    if existing:
        check(read(existing.parent / "release.json")["heads"] == heads, "Cached head release differs")
        return ref(root, existing)
    body = {"model": model, "configuration": cfg, "features": feature_ref, "dataset": dataset_ref,
            "heads": heads, "feature_fit_split": "FIT", "selection_split": "DEV-S", "confirm_excluded": True}
    return save(root, selections, "postlim_aya_heads", protocol, dataset, model,
                [feature_ref, *[heads[p][l] for p in POOLS for l in LANGUAGES]],
                CPU_PACKAGES, {"release.json": json_bytes(body)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", required=True)
    sub = parser.add_subparsers(dest="task", required=True)
    gpu = sub.add_parser("extract")
    gpu.add_argument("--dataset-manifest", required=True)
    gpu.add_argument("--revision")
    cpu = sub.add_parser("fit")
    cpu.add_argument("--features", required=True, type=json.loads)
    args = parser.parse_args()
    root = phase1_root(args.phase1_root)
    protocol = read(REPO / "configs" / "protocol.json")
    if args.task == "extract":
        print("AYA_FEATURES =", json.dumps(extract(root, args.dataset_manifest, protocol, args.revision)), flush=True)
    else:
        print("AYA_HEADS =", json.dumps(fit_probes(root, args.features, protocol)), flush=True)


if __name__ == "__main__":
    main()

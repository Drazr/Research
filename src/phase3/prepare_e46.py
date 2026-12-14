"""C1 metadata-only binding for the final preliminary experiment."""
import argparse
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import platform

from src.common.contracts import ContractError, canonical_bytes, fingerprint, require_sha256
from src.common.storage import MARKER, new_run_id, phase1_root, publish, within


SUPPORT_CODE_COMMIT = "0656bc5968dd2e2b2b10bbe10cee4236a18a9d09"
LANGUAGES = ("en", "hi", "bn", "te")
TARGETS = ("en", "hi", "te")
DRAWS = (1, 2)
POOLINGS = ("last_caption", "caption_mean")
DEPTHS = {"qwen": 18, "gemma": 17}
EXPECTED_SIZES = ((103, 101), (92, 89), (105, 97))
PANEL = {"body_part.n.01", "building.n.01", "clothing.n.01", "furniture.n.01",
         "person.n.01", "plant.n.02", "sky.n.01"}
E07_REPORTS = {
    "qwen": {"path": "phase2/results/e07/qwen/20261119T230606Z-f629f48ed8e7431b930fce6b47d8fd53/_COMPLETE.json",
             "sha256": "f8bda6f082862a07a15b42d497d605894ab4ceed7403dfdb257d9ff013f3ee09"},
    "gemma": {"path": "phase2/results/e07/gemma/20261119T230653Z-7ee10a1674f245ea97d5e50a6a6645ae/_COMPLETE.json",
              "sha256": "4603c8d8120d816ce14a7c299e561248a1f63fa670ac6c776e7a6034f09bdd95"},
}


def check(condition, message):
    if not condition:
        raise ContractError(message)


def metadata(root, ref, expected_kind):
    """Authenticate only the completion marker. Payloads are read explicitly."""
    require_sha256(ref["sha256"])
    marker = within(root, ref["path"])
    check(marker.name == MARKER, "Expected a completion marker")
    raw = marker.read_bytes()
    check(sha256(raw).hexdigest() == ref["sha256"], f"Marker checksum mismatch: {marker}")
    manifest = json.loads(raw)
    check(manifest["schema_version"] == "stage1.v1" and manifest["status"] == "passed"
          and manifest["kind"] == expected_kind, f"Incompatible marker: {marker}")
    return marker.parent, manifest


def payload(artifact, name):
    folder, manifest = artifact
    raw = within(folder, name).read_bytes()
    check(sha256(raw).hexdigest() == manifest["files"][name], f"Payload checksum mismatch: {folder / name}")
    return raw


def bind_cohorts(screen_ids, categories, primary, targets, resolutions):
    screen = set(screen_ids)
    check(len(screen_ids) == len(screen) == 360, "Wrong SCREEN population")
    check(len(categories) == len(set(categories)) == 25 and len(set(primary)) == 14
          and set(primary) <= set(categories), "Wrong category inventory")
    check(set(targets) == screen, "Incomplete SCREEN target records")
    views = {}
    for row in resolutions:
        iid, lang, draw = row["image_id"], row["language"], row["draw_key"]
        key = (iid, lang, draw)
        check(row["split"] == "SCREEN" and iid in screen and lang in LANGUAGES
              and draw in DRAWS and key not in views, "Unexpected or duplicate caption view")
        changed = row["selected_text_sha256"] != row["draw0_text_sha256"]
        check(changed == (row["bucket"] == "changed_text_vs_draw0"), "Wrong E07 changed-text bucket")
        views[key] = row
    check(len(views) == len(screen) * len(LANGUAGES) * len(DRAWS), "Incomplete E07 view audit")
    changed = {}
    for lang, draw in product(LANGUAGES, DRAWS):
        changed[lang, draw] = {iid for iid in screen
                               if views[iid, lang, draw]["bucket"] == "changed_text_vs_draw0"}
    check(all(not changed["bn", draw] for draw in DRAWS), "Unexpected Bengali alternate views")
    cohorts, common = [], set(primary)
    for pair, expected in zip(combinations(TARGETS, 2), EXPECTED_SIZES):
        for draw, size in zip(DRAWS, expected):
            a, b = pair
            ids = sorted(changed[a, draw] & changed[b, draw])
            check(len(ids) == size, f"Unexpected paired cohort for {pair}, draw {draw}")
            support = {}
            for category in primary:
                j = categories.index(category)
                values = [targets[iid][j] for iid in ids]
                support[category] = {"positive": values.count(1), "negative": values.count(0)}
            common &= {cat for cat, counts in support.items() if min(counts.values()) >= 20}
            cohorts.append({"targets": list(pair), "draw": draw, "image_ids": ids,
                            "sources": [lang for lang in LANGUAGES if lang not in pair],
                            "support": support})
    check(common == PANEL, "Unexpected common seven-category panel")
    return cohorts, views


def prepare(root, storage_scope, worker_hash):
    analyses = {model: metadata(root, ref, "phase2_analysis_block")
                for model, ref in E07_REPORTS.items()}
    reports = {model: json.loads(payload(artifact, "body.json")) for model, artifact in analyses.items()}
    plan_ref = reports["qwen"]["plan"]
    phase2_plan = metadata(root, plan_ref, "phase2_plan")
    plan = json.loads(payload(phase2_plan, "body.json"))
    dataset_id, protocol_id = plan["dataset_fingerprint"], plan["protocol_fingerprint"]

    def bound(ref, kind):
        artifact = metadata(root, ref, kind)
        marker = artifact[1]
        check(marker["dataset_fingerprint"] == dataset_id and marker["protocol_fingerprint"] == protocol_id,
              f"Dataset or protocol mismatch: {ref['path']}")
        return artifact

    audit_ref, stage4_ref, dataset_ref = (plan[k] for k in ("e07_audit", "stage4_plan", "stage1_dataset"))
    audit_artifact = bound(audit_ref, "phase2_e07_audit")
    audit = json.loads(payload(audit_artifact, "body.json"))
    check(plan["schema"] == "phase2.plan.v1" and plan["confirm_excluded"] is True
          and audit["schema"] == "phase2.e07_audit.v1" and audit["verdict"] == "passed_restricted"
          and audit["draw0_verified"] is True and audit["confirm_excluded"] is True
          and audit["dataset_ref"] == dataset_ref and audit["stage4_release"] == plan["stage4_release"]
          and audit["lineage_identity"] == plan["lineage_identity"], "Wrong plan or E07 audit lineage")
    stage4 = bound(stage4_ref, "stage4_plan")
    stage4_body = json.loads(payload(stage4, "body.json"))
    check(stage4_body["schema"] == "stage4.plan.v1" and stage4_body["bootstrap"]["draws"] == 2000
          and stage4_body["bootstrap"]["seed"] == 2026111804 and plan["bootstrap"]["shape"] == [2000, 360],
          "Wrong Stage 4 bootstrap")
    boot_file_hash = stage4[1]["files"]["bootstrap.npy"]
    require_sha256(boot_file_hash)
    screen_ids, categories = stage4_body["screen_ids"], stage4_body["categories"]
    dataset = bound(dataset_ref, "stage1_dataset")
    targets = {}
    for line in payload(dataset, "targets.jsonl").splitlines():
        row = json.loads(line)
        if row["split"] == "SCREEN":
            iid, values = row["image_id"], row["values"]
            check(iid not in targets and len(values) == 25 and set(values) <= {0, 1, None},
                  "Invalid SCREEN target row")
            targets[iid] = values
    check(targets["6a20677eee04fd08"][categories.index("plant.n.02")] is None, "Known mask changed")
    resolutions = map(json.loads, payload(audit_artifact, "draw_resolutions.jsonl").splitlines())
    cohorts, views = bind_cohorts(screen_ids, categories, stage4_body["primary"], targets, resolutions)
    print(json.dumps({"event": "e46_cohorts_verified", "images": [len(c["image_ids"]) for c in cohorts]}),
          flush=True)
    blocks = {}
    for model, depth in DEPTHS.items():
        report = reports[model]
        check(analyses[model][1]["dataset_fingerprint"] == dataset_id
              and analyses[model][1]["protocol_fingerprint"] == protocol_id
              and report["schema"] == "phase2.analysis.v1" and report["experiment"] == "E07"
              and report["model"] == model and report["midpoint_depth"] == depth
              and report["condition"] == "image_caption" and report["confirm_excluded"] is True
              and report["e07_verdict"] == "passed_restricted" and report["plan"] == plan_ref
              and report["plan_identity"] == plan["plan_identity"] and report["e07_audit_ref"] == audit_ref
              and report["bootstrap"] == plan["bootstrap"] and report["draw0_parity_check"]["passed"] is True,
              f"Wrong E07 analysis lineage: {model}")
        release = bound(report["e07_release_ref"], "phase2_e07_release")
        release_body = json.loads(payload(release, "body.json"))
        model_id = release_body["model_fingerprint"]
        require_sha256(model_id)
        check(release_body["model"] == model and release_body["midpoint_depth"] == depth
              and release_body["confirm_excluded"] is True and release_body["e07_audit_ref"] == audit_ref,
              f"Wrong E07 feature release: {model}")
        blocks[model] = {pool: {} for pool in POOLINGS}
        for pool, lang in product(POOLINGS, TARGETS):
            ref = report["prediction_block_refs"][pool][lang]
            artifact = bound(ref, "phase2_prediction_block")
            pred = json.loads(payload(artifact, "body.json"))
            identity = {"schema": "phase2.prediction.v1", "experiment": "E07", "model": model,
                        "midpoint_depth": depth, "split": "SCREEN", "condition": "image_caption",
                        "pooling": pool, "target_language": lang, "plan": plan_ref,
                        "plan_identity": plan["plan_identity"], "confirm_excluded": True,
                        "category_order": categories, "screen_ids_sha256": fingerprint(screen_ids),
                        "e07_audit_ref": audit_ref, "e07_release_ref": report["e07_release_ref"]}
            check(all(pred[k] == v for k, v in identity.items())
                  and artifact[1]["model_fingerprint"] == model_id, f"Wrong prediction identity: {ref['path']}")
            anchor_ref = pred["draw0_block_ref"]
            anchor = bound(anchor_ref, "stage4_prediction_block")
            anchor_body = json.loads(payload(anchor, "body.json"))
            check(anchor_body["plan"] == stage4_ref and anchor_body["block"]["split"] == "SCREEN"
                  and stage4_body["blocks"][anchor_body["block_id"]] == anchor_body["block"],
                  f"Wrong draw-0 block: {anchor_ref['path']}")
            systems = {route["source_language"]: route["source_system_ref"] for route in pred["routes"]}
            check(set(systems) == set(LANGUAGES) and len(pred["routes"]) == len(LANGUAGES)
                  and {s["group_id"] for s in systems.values()}
                  == {route["source_group"] for route in anchor_body["block"]["routes"]},
                  "Changed and draw-0 head inventories differ")
            for system in systems.values():
                ordinary = stage4_body["ordinary"][system["group_id"]]
                check(all(system[key] == ordinary[key] for key in ("selection", "candidate", "C")),
                      "Changed and draw-0 head identity differs")
            anchor_ids = {row["image_id"]: row["caption_id"] for row in anchor_body["rows"]
                          if row["language"] == lang and row["split"] == "SCREEN"}
            check(len(anchor_body["rows"]) == len(screen_ids) and set(anchor_ids) == set(screen_ids),
                  f"Wrong draw-0 rows: {anchor_ref['path']}")
            # E07 scores each unique changed text once and uses its first draw's caption ID.
            canonical_ids = {}
            for iid, draw in product(screen_ids, DRAWS):
                view = views[iid, lang, draw]
                canonical_ids.setdefault((iid, view["selected_text_sha256"]), view["selected_caption_id"])
            indices = {}
            for draw in DRAWS:
                mapped = pred["draw_indices"][f"draw_{draw}"]["changed_row_map"]
                expected = {}
                for idx, iid in enumerate(screen_ids):
                    view = views[iid, lang, draw]
                    check(anchor_ids[iid] == view["draw0_caption_id"], "Draw-0 caption identity mismatch")
                    if view["bucket"] == "changed_text_vs_draw0":
                        digest = view["selected_text_sha256"]
                        expected[str(idx)] = (iid, canonical_ids[iid, digest], digest)
                actual = {i: (row["image_id"], row["caption_id"], row["caption_text_sha256"])
                          for i, row in mapped.items()}
                check(actual == expected, f"Changed-row map mismatch: {model}/{pool}/{lang}/{draw}")
                for key, row in mapped.items():
                    idx = row["changed_view_index"]
                    check(type(idx) is int and indices.setdefault(idx, actual[key]) == actual[key],
                          f"Inconsistent changed-view index: {ref['path']}")
            check(set(indices) == set(range(pred["n_changed_views"]))
                  and len(set(indices.values())) == len(indices), f"Incomplete changed-view index: {ref['path']}")
            blocks[model][pool][lang] = {"changed": ref, "draw0": anchor_ref, "model_fingerprint": model_id}
        print(json.dumps({"event": "e46_model_metadata_verified", "model": model}), flush=True)

    inputs = {"phase2_plan": plan_ref, "e07_reports": E07_REPORTS, "e07_audit": audit_ref,
              "dataset": dataset_ref, "stage4_plan": stage4_ref}
    body = {"schema": "phase3.e46_plan.v1", "experiment": "E46", "inputs": inputs,
            "confirm_excluded": True, "split": "SCREEN", "condition": "image_caption",
            "categories": categories, "panel": [c for c in categories if c in PANEL], "screen_ids": screen_ids,
            "cohorts": cohorts, "models": DEPTHS, "poolings": list(POOLINGS), "primary_pooling": "caption_mean",
            "blocks": blocks, "bootstrap": dict(plan["bootstrap"], file_sha256=boot_file_hash),
            "decision": {"presence_threshold": 0.5, "turnover_floor": 0.05, "equivalence_margin": 0.03},
            "worker_sha256": worker_hash, "support_code_commit": SUPPORT_CODE_COMMIT}
    for owner in (*DEPTHS, "synthesis"):
        within(root, f"phase3/results/e46/{owner}").mkdir(parents=True, exist_ok=True)
    run = new_run_id()
    marker = publish(root, f"phase3/plans/e46/{run}", {
        "kind": "phase3_e46_plan", "status": "passed", "run_id": run, "storage_scope": storage_scope,
        "code_commit": SUPPORT_CODE_COMMIT, "worker_sha256": worker_hash, "dataset_fingerprint": dataset_id,
        "protocol_fingerprint": protocol_id, "model_fingerprint": None, "seeds": {"bootstrap": 2026111804},
        "software_versions": {"python": platform.python_version()},
        "upstream_artifacts": [plan_ref, audit_ref, dataset_ref, stage4_ref, *E07_REPORTS.values()],
    }, {"body.json": canonical_bytes(dict(body, identity=fingerprint(body)))}) / MARKER
    return {"path": marker.relative_to(root).as_posix(), "sha256": sha256(marker.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", type=Path, required=True)
    parser.add_argument("--storage-scope", choices=("persistent-drive", "local-development"),
                        default="local-development")
    args = parser.parse_args()
    result = prepare(phase1_root(args.phase1_root), args.storage_scope, sha256(Path(__file__).read_bytes()).hexdigest())
    print(json.dumps({"status": "passed", "e46_plan": result, "e46_complete": False}))


if __name__ == "__main__":
    main()

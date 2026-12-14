
"""Plan authentication and immutable publication shared by Phase 5 Stage 2."""
import argparse
import json
from pathlib import Path

from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.phase2.inputs import bind_phase1
from src.stage2.schema import check, plain
from src.stage3.artifacts import Store, array_bytes

from .contracts import GATES, LANGUAGES, ROOT, fit_folds
from .prepare import BASE_COMMIT, emit


def explicit_ref(ref):
    check(isinstance(ref, dict) and set(ref) == {"path", "sha256"}, "Use an explicit path and SHA-256 reference")
    return ref


def load_plan(root, track, ref, *, binding=False):
    protocol = json.loads((ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
    store = Store(root, protocol)
    kind = f"p5_track_{track}_plan"
    ref, _, marker = store.marker(explicit_ref(ref), kind)
    store.dataset = marker["dataset_fingerprint"]
    plan = store.json(ref, "body.json", kind)
    common = plan["common"]
    check(plan["schema"] == f"phase5.track_{track}.plan.v1" and common["confirm_excluded"] is True,
          "Wrong Stage 1 schema or split authorization")
    names = ("prepare.py", "contracts.py", "prompts.py", "references.json")
    check(plan["source_sha256"] == {n: file_sha256(Path(__file__).with_name(n)) for n in names},
          "Stage 1 source mismatch")
    check(plan["p5_document_sha256"] == file_sha256(ROOT / "P5.md"), "Wrong frozen Stage 1 P5 document")
    ids = common["ids"]
    check(set(ids) == {"FIT", "DEV-S", "DEV-C", "SCREEN"}
          and all(len(v) == protocol["split_sizes"][k] for k, v in ids.items())
          and len({i for v in ids.values() for i in v}) == sum(map(len, ids.values()))
          and common["categories"] == protocol["primary_categories"]
          and tuple(common["languages"]) == LANGUAGES, "Unexpected frozen row/category inventory")
    if track == "a":
        check(plan["gates"] == GATES and plan["fit_folds"] == fit_folds(ids["FIT"]), "A1 decisions or folds differ")
    else:
        check(plan["prompt_contract"]["digest"] == plan["source_sha256"]["prompts.py"], "B1 prompt digest differs")
    upstream = None
    if binding:
        upstream = bind_phase1(root, protocol, common["stage4_release"])
        expected = dict(dataset=upstream.dataset_ref, stage4_plan=upstream.stage4_plan.reference,
                        stage3_registry=upstream.stage3_registry_ref, stage2_suite=upstream.suite_ref,
                        model_plans=upstream.model_plan_refs, lineage=upstream.lineage_identity)
        check(all(common[k] == plain(v) for k, v in expected.items())
              and upstream.dataset_fingerprint == store.dataset
              and common["bootstrap"]["counts_input_sha256"] == upstream.bootstrap_sha256
              and common["bootstrap"]["shape"] == list(upstream.bootstrap_shape)
              and common["ids"]["SCREEN"] == list(upstream.stage4_plan["screen_ids"]),
              "Stage 1 handoff does not bind this accepted release")
    return store, ref, plan, upstream


def publish_body(store, namespace, kind, body, upstream, arrays=None):
    meta = run_metadata(kind, store.protocol, BASE_COMMIT, store.dataset, "persistent-drive")
    meta["upstream_artifacts"] = list(upstream)
    files = {"body.json": json_bytes(body)}
    files.update({name + ".npy": array_bytes(array) for name, array in (arrays or {}).items()})
    directory = publish(store.root, f"phase5/{namespace}/{meta['run_id']}", meta, files)
    reader = Store(store.root, store.protocol)
    reader.dataset = store.dataset
    ref = reader.ref(directory / "_COMPLETE.json")
    reader.complete(ref, kind)
    check(reader.json(ref, "body.json", kind) == body, "Published body did not read back unchanged")
    return ref


def verify_output(store, ref, kind, expected):
    ref = explicit_ref(ref)
    store.complete(ref, kind)
    body = store.json(ref, "body.json", kind)
    check(all(body.get(k) == v for k, v in expected.items()), "Incompatible Stage 2 resume reference")
    return body


def receipt(name, ref):
    print(f"{name} = {json.dumps(ref)}", flush=True)


def cli(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--phase1-root", type=phase1_root, required=True)
    parser.add_argument("--plan", type=json.loads, required=True)
    return parser

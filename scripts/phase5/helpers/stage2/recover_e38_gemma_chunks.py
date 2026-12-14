"""Run after cells 2 and 3 of B2 E38, before cell 4."""
import hashlib
import json

assert MODEL == "gemma"
assert not SMOKE_ONLY
last_ref = {
    "path": "phase5/track_b/outputs/b2/e38/gemma/screen_cued/chunks/20261128T093445Z-7a5dcf326204434b9cc11d171db17a9f/_COMPLETE.json",
    "sha256": "123019870f2222ad2211c697f1f7885c44d36c38618cc896c3f0f0c9d25c2d1e",
}


def read_chunk(path):
    marker_bytes = path.read_bytes()
    marker = json.loads(marker_bytes)
    if marker["status"] != "passed" or marker["kind"] != "p5_b2_chunk":
        raise ValueError("Not a completed B2 chunk")
    data = path.with_name("body.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != marker["files"]["body.json"]:
        raise ValueError("Chunk body checksum mismatch")
    ref = dict(path=path.relative_to(PHASE1_ROOT).as_posix(),
               sha256=hashlib.sha256(marker_bytes).hexdigest())
    return ref, marker, json.loads(data)


anchor_ref, anchor_marker, anchor = read_chunk(PHASE1_ROOT / last_ref["path"])
assert anchor_ref == last_ref
assert anchor["plan_ref"] == P5_TRACK_B_PLAN
assert anchor["worker"] == "e38" and anchor["model"] == "gemma"
identity = ("schema", "plan_ref", "plan_sha256", "worker", "model", "config_identity",
            "source_sha256", "confirm_excluded", "attention_status")
namespace = PHASE1_ROOT / "phase5/track_b/outputs/b2/e38/gemma"
inventory = {(anchor["component"], anchor["chunk"]): (anchor_ref, anchor["row_inventory"])}
for component in ("fit", "screen_cued"):
    for path in sorted((namespace / component / "chunks").glob("*/_COMPLETE.json")):
        try:
            ref, marker, body = read_chunk(path)
        except (OSError, ValueError, KeyError) as exc:
            print("Unreadable chunk:", path.parent.name, exc)
            continue
        if any(marker.get(k) != anchor_marker[k] for k in ("protocol_fingerprint", "dataset_fingerprint")):
            continue
        if body.get("component") != component or any(body.get(k) != anchor[k] for k in identity):
            continue
        key = component, body["chunk"]
        if key in inventory and inventory[key][1] != body["row_inventory"]:
            raise ValueError(f"Conflicting row inventory for {key}")
        inventory.setdefault(key, (ref, body["row_inventory"]))

missing = sorted({("screen_cued", start) for start in range(0, 39424, 256)} - inventory.keys())
if missing:
    raise RuntimeError(f"Drive is missing {len(missing)} previously completed SCREEN chunks: {missing[:5]}")
if not any(component == "fit" for component, _ in inventory):
    raise RuntimeError("No compatible FIT chunks are visible on Drive.")
RESUME_CHUNKS = [inventory[key][0] for key in sorted(inventory)]
print("Resume chunks:", {c: sum(key[0] == c for key in inventory) for c in ("fit", "screen_cued")})


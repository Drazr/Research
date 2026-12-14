"""Search XM3600 for related images under the frozen, score-blind audit rules."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, __version__ as pillow_version

from src.common.data import SOURCES, json_bytes, jsonl, run_metadata
from src.common.storage import file_sha256, phase1_root, publish, within
from src.postlim import related_image_stage1 as frozen
from src.stage2.schema import check
from src.stage3.artifacts import Store


KIND = "related_image_pairs"


def progress(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def bind(store, reference):
    _, _, marker = store.marker(reference, frozen.KIND)
    store.dataset = marker["dataset_fingerprint"]
    rules = store.json(reference, "body.json", frozen.KIND)
    check(rules["schema"] == "postlim.related_image_rules.v1"
          and rules["probe_scores_opened"] is False
          and rules["matching"] == frozen.RULES
          and rules["worker_sha256"] == file_sha256(Path(frozen.__file__))
          and rules["versions"] == dict(opencv=cv2.__version__, numpy=np.__version__, pillow=pillow_version),
          "Stage 1 detector identity differs")
    fixtures = rules["fixtures"]
    counts = fixtures["counts"]
    check(fixtures["sample_size"] == 24 and counts["exact"] == 24 and counts["tile_shuffle_flags"] == 0
          and all(counts[name] >= 18 for name in ("resize", "reencode", "rotation")),
          "Stage 1 fixture requirements did not pass")
    lock, dataset = rules["p3_lock"], rules["dataset"]
    check(marker["upstream_artifacts"] == [lock, dataset], "Stage 1 upstream lineage differs")
    plan = store.json(lock, "body.json", "p3_lock")
    check(plan["dataset"] == dataset, "Lock dataset differs")
    partitions = store.json(dataset, "splits.json", "stage1_dataset")
    members = {image: split for split, images in partitions.items() for image in images}
    check({k: len(v) for k, v in partitions.items()} == frozen.SPLITS == rules["split_counts"]
          and len(members) == rules["verified_images"] == 3600 and partitions["CONFIRM"] == plan["ids"]
          and sorted(partitions["FIT"][:24]) == rules["fixture_ids"], "Stage 1 split inventory differs")
    data = store.json(dataset, "dataset.json", "stage1_dataset")
    source = data["source_artifact"]
    files = {}
    for row in store.rows(dataset, "records.jsonl"):
        image = row["image_id"]
        entry = row["image_path"], row["image_sha256"]
        check(row["split"] == members.get(image) and entry[0] == f"{source}/images/{image}.jpg"
              and files.setdefault(image, entry) == entry, "Image record lineage differs")
    check(files.keys() == members.keys() and len({e[1] for e in files.values()}) == len(members),
          "Image records incomplete or exact hashes changed")
    attribution = within(store.root, f"{source}/image_attributions.csv")
    check(file_sha256(attribution) == rules["attribution_sha256"] == SOURCES["image_attributions.csv"][1],
          "Attribution checksum differs")
    with attribution.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        check(reader.fieldnames == rules["attribution_columns"], "Attribution schema differs")
        rows = {}
        for row in reader:
            image = row["ImageID"].strip().lower()
            check(image not in rows, "Repeated attribution row")
            rows[image] = row
    joined = members.keys() & rows.keys()
    check(len(joined) == rules["attribution_joined"]
          and sorted(members.keys() - joined) == rules["attribution_missing"], "Attribution coverage differs")
    return marker, rules, members, files, {image: rows[image] for image in sorted(joined)}


def signature_row(image):
    values = tuple(frozen.signatures(image))
    # A tiny image may lack the crop. Repeating a full-view hash preserves all minima.
    return values + (values[0],) * (8 - len(values))


def scan_signatures(hashes, batch_size=32, report=False):
    """Return every qualifying pair and its minimum distance, in row order."""
    candidates = {}
    coverage = 0
    total = len(hashes)
    cutoff = frozen.RULES["hash_hamming_max"]
    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        left, right = np.where(np.arange(start, stop)[:, None] < np.arange(start, total)[None, :])
        left += start
        right += start
        coverage += len(left)
        distances = np.full(len(left), 64, dtype=np.uint8)
        for view in range(hashes.shape[1]):
            xor = np.bitwise_xor(hashes[left, view, None], hashes[right])
            np.minimum(distances, np.bitwise_count(xor).min(axis=1), out=distances)
        for index in np.flatnonzero(distances <= cutoff):
            candidates[int(left[index]), int(right[index])] = int(distances[index])
        if report and (start % (batch_size * 20) == 0 or stop == total):
            progress("related_image_fingerprint_progress", images=stop, total=total,
                     compared_pairs=coverage, candidates=len(candidates))
    return candidates, coverage


def decoded_digest(image):
    return hashlib.sha256(f"{image.width}x{image.height}:".encode("ascii") + image.tobytes()).digest()


def visual_evidence(left, right, pixel_equal, distance):
    if pixel_equal and left.size == right.size and left.tobytes() == right.tobytes():
        return {"method": "identical_decoded_rgb", "hash_hamming": distance}
    if distance is None:
        return None
    rule = frozen.RULES
    a = np.asarray(left.resize((64, 64)), dtype=float).ravel()
    for angle in (0, 90, 180, 270):
        view = right.rotate(angle, expand=True)
        aspect = abs(np.log((left.width / left.height) / (view.width / view.height)))
        if aspect > rule["log_aspect_tolerance"]:
            continue
        b = np.asarray(view.resize((64, 64)), dtype=float).ravel()
        minimum_std = min(a.std(), b.std())
        mae = np.abs(a - b).mean()
        if minimum_std >= rule["pixel_min_std"] and mae <= rule["pixel_mae_max"]:
            correlation = np.corrcoef(a, b)[0, 1]
            if correlation >= rule["pixel_correlation_min"]:
                return dict(method="pixel_agreement", hash_hamming=distance, rotation=angle,
                            mae=float(mae), correlation=float(correlation), min_std=float(minimum_std),
                            log_aspect_difference=float(aspect))
    if frozen.geometric_match(left, right):
        return dict(method="geometric_overlap", hash_hamming=distance, frozen_orb_pass=True)
    return None


def fixture_check():
    rng = np.random.default_rng(frozen.RULES["seed"])
    base = Image.fromarray(rng.integers(0, 256, size=(160, 144, 3), dtype=np.uint8))
    unrelated = Image.fromarray(rng.integers(0, 256, size=(160, 144, 3), dtype=np.uint8))
    images = [base, base.copy(), base.rotate(90, expand=True), unrelated, unrelated.copy()]
    signatures = [signature_row(image) for image in images]
    expected = {}
    for i, j in combinations(range(len(images)), 2):
        distance = min((a ^ b).bit_count() for a in signatures[i] for b in signatures[j])
        if distance <= frozen.RULES["hash_hamming_max"]:
            expected[i, j] = distance
    candidates, coverage = scan_signatures(np.asarray(signatures, dtype=np.uint64), batch_size=2)
    check(candidates == expected and coverage == 10, "Batched candidate fixture differs from brute force")
    accepted = set()
    for i, j in combinations(range(len(images)), 2):
        result = visual_evidence(images[i], images[j], decoded_digest(images[i]) == decoded_digest(images[j]),
                                 candidates.get((i, j)))
        check(bool(result) == frozen.related(images[i], images[j]), "Frozen visual verifier fixture differs")
        if result:
            accepted.add((i, j))
    check(accepted == {(0, 1), (0, 2), (1, 2), (3, 4)}, "Visual control fixture differs")
    return dict(compared=coverage, candidates=len(candidates), verified=len(accepted))


def normalized(value):
    return " ".join(value.casefold().split())


def source_cues(attribution, index):
    buckets = defaultdict(list)
    for image, row in attribution.items():
        md5 = normalized(row["OriginalMD5"] or "")
        original = (row["OriginalURL"] or "").strip()
        landing = (row["OriginalLandingURL"] or "").strip()
        author = (row["AuthorProfileURL"] or "").strip() or normalized(row["Author"] or "")
        title = normalized(row["Title"] or "")
        if re.fullmatch("[a-f0-9]{32}", md5):
            buckets["shared_original_md5", md5].append(index[image])
        for cue, value in (("shared_original_url", original), ("shared_landing_url", landing),
                           ("shared_author", author), ("shared_title", title)):
            if value:
                buckets[cue, value].append(index[image])
        if author and title:
            buckets["shared_title_and_author", (title, author)].append(index[image])
    groups = []
    pairs = defaultdict(set)
    for (cue, _), members in sorted(buckets.items()):
        if len(members) < 2:
            continue
        members = sorted(members)
        groups.append((cue, members))
        # Keep broad author/title-only cues in compact groups, without growing a quadratic pair list.
        if cue not in ("shared_author", "shared_title"):
            for pair in combinations(members, 2):
                pairs[pair].add(cue)
    return pairs, groups


def detect(store, members, files, attribution):
    ids = sorted(members)
    index = {image: i for i, image in enumerate(ids)}
    cues, groups = source_cues(attribution, index)
    signatures = np.empty((len(ids), 8), dtype=np.uint64)
    decoded = defaultdict(list)
    started = perf_counter()
    with TemporaryDirectory(prefix="related-image-") as local:
        local = Path(local)
        for i, image in enumerate(ids):
            path, digest = files[image]
            payload = within(store.root, path).read_bytes()
            check(hashlib.sha256(payload).hexdigest() == digest, f"Image checksum differs: {image}")
            try:
                rgb = frozen.decode(payload)
            except (ValueError, OSError) as exc:
                raise RuntimeError(f"Image decode failed: {image}") from exc
            signatures[i] = signature_row(rgb)
            decoded[decoded_digest(rgb)].append(i)
            (local / f"{i}.jpg").write_bytes(payload)
            if (i + 1) % 300 == 0 or i + 1 == len(ids):
                progress("related_image_inventory_progress", images=i + 1, total=len(ids))
        inventory_seconds = perf_counter() - started
        candidates, compared = scan_signatures(signatures, report=True)
        check(compared == len(ids) * (len(ids) - 1) // 2, "Incomplete pair search")
        equal = {pair for copies in decoded.values() for pair in combinations(copies, 2)}
        search_seconds = perf_counter() - started - inventory_seconds

        @lru_cache(maxsize=16)
        def image_at(i):
            return frozen.decode((local / f"{i}.jpg").read_bytes())

        visual_pairs = set(candidates) | equal
        outcomes = []
        split_counts = defaultdict(Counter)
        role_order = {split: i for i, split in enumerate(frozen.SPLITS)}
        todo = sorted(visual_pairs | cues.keys())
        for position, pair in enumerate(todo, 1):
            i, j = pair
            left, right = ids[i], ids[j]
            roles = [members[left], members[right]]
            split_key = "/".join(sorted(roles, key=role_order.__getitem__))
            visual = pair in visual_pairs
            evidence = (visual_evidence(image_at(i), image_at(j), pair in equal, candidates.get(pair))
                        if visual else None)
            status = "verified_visual" if evidence else "unresolved" if pair in cues else "rejected_visual"
            split_counts[split_key][status] += 1
            split_counts[split_key]["visual_candidates"] += int(visual)
            split_counts[split_key]["provenance_candidates"] += int(pair in cues)
            if status != "rejected_visual":
                outcomes.append(dict(images=[left, right], splits=roles, status=status, evidence=evidence,
                                     cues=sorted(cues.get(pair, ())),
                                     reason=None if evidence else "provenance_cue_without_verified_visual_link"))
            if position % 200 == 0 or position == len(todo):
                progress("related_image_verifier_progress", candidates=position, total=len(todo))
        image_at.cache_clear()
    split_sizes = Counter(members.values())
    statuses = ("verified_visual", "rejected_visual", "unresolved")
    for left in frozen.SPLITS:
        for right in frozen.SPLITS:
            if role_order[left] > role_order[right]:
                continue
            counts = split_counts[f"{left}/{right}"]
            for field in (*statuses, "visual_candidates", "provenance_candidates"):
                counts.setdefault(field, 0)
            counts["fingerprint_compared"] = (split_sizes[left] * split_sizes[right] if left != right
                                              else split_sizes[left] * (split_sizes[left] - 1) // 2)
    totals = sum(split_counts.values(), Counter())
    check(totals["fingerprint_compared"] == compared
          and totals["visual_candidates"] == len(visual_pairs)
          and totals["provenance_candidates"] == len(cues)
          and sum(totals[status] for status in statuses) == len(todo)
          and totals["verified_visual"] + totals["unresolved"] == len(outcomes),
          "Pair evidence totals do not reconcile")
    coverage = dict(images=len(ids), fingerprint_pairs=compared, fingerprint_candidates=len(candidates),
                    decoded_equality_candidates=len(equal), unique_candidates=len(todo),
                    by_split={key: dict(value) for key, value in sorted(split_counts.items())},
                    totals=dict(totals), seconds=dict(inventory=inventory_seconds, search=search_seconds,
                    verification=perf_counter() - started - inventory_seconds - search_seconds))
    provenance = [dict(cue=cue, images=[ids[i] for i in group]) for cue, group in groups]
    return coverage, outcomes, provenance


def run(store, reference):
    marker, rules, members, files, attribution = bind(store, reference)
    fixture = fixture_check()
    progress("related_image_stage2_bound", images=len(members), attribution_rows=len(attribution), fixture=fixture)
    coverage, outcomes, provenance = detect(store, members, files, attribution)
    body = dict(schema="postlim.related_image_pairs.v1", rules=reference, p3_lock=rules["p3_lock"],
                dataset=rules["dataset"], coverage=coverage, fixtures=fixture, matching=frozen.RULES,
                versions=rules["versions"], worker_sha256=file_sha256(Path(__file__)),
                frozen_worker_sha256=rules["worker_sha256"], probe_scores_opened=False,
                event_audit=dict(attribution_rows=len(attribution), explicit_event_field_available=False,
                                 corroborated_event_pairs=0, unresolved_cue_groups=len(provenance),
                                 scope="Pinned attribution only. Source cues do not verify a shared occurrence."))
    meta = run_metadata(KIND, store.protocol, marker["code_commit"], store.dataset, "persistent-drive")
    meta["upstream_artifacts"] = [reference, rules["p3_lock"], rules["dataset"]]
    payloads = {"body.json": json_bytes(body), "pairs.jsonl": jsonl(outcomes), "provenance.jsonl": jsonl(provenance)}
    folder = publish(store.root, f"postlim/p4/related-images/stage2/{meta['run_id']}", meta, payloads)
    reader = Store(store.root, store.protocol)
    result = reader.ref(folder / "_COMPLETE.json")
    check(all(reader.payload(result, name, KIND) == payload for name, payload in payloads.items()),
          "Pair receipt readback differs")
    progress("related_image_stage2_passed", counts=coverage["totals"], event_audit=body["event_audit"])
    print("RELATED_IMAGE_PAIRS =", json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--rules", type=json.loads, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    protocol = json.loads((frozen.ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
    run(Store(phase1_root(args.phase1_root), protocol), args.rules)


if __name__ == "__main__":
    main()

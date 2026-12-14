"""Bind the score-blind XM3600 related-image audit and freeze its rules."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, __version__ as pillow_version

from src.common.data import SOURCES, json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish, within
from src.stage2.schema import check
from src.stage3.artifacts import Store


ROOT = Path(__file__).resolve().parents[2]
KIND = "related_image_rules"
SPLITS = {"FIT": 2160, "DEV-S": 180, "DEV-C": 180, "SCREEN": 360, "CONFIRM": 720}
RULES = {
    "hash_hamming_max": 12, "hash_size": 64, "candidate_center_crop": 0.8,
    "pixel_mae_max": 7.0, "pixel_correlation_min": .97, "pixel_min_std": 8.0, "log_aspect_tolerance": .04,
    "orb_side_max": 768, "orb_features": 1200, "orb_ratio": .75,
    "ransac_pixels": 3.0, "min_inliers": 24, "min_inlier_fraction": .55,
    "min_overlap_hull_fraction": .12, "seed": 20261124,
}


def decode(data):
    with Image.open(io.BytesIO(data)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def fingerprint(image):
    values = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    block = cv2.dct(values)[:8, :8].ravel()
    bits = np.packbits(block > np.median(block[1:])).tobytes()
    return int.from_bytes(bits, "big")


def signatures(image):
    width, height = image.size
    inset = (1 - RULES["candidate_center_crop"]) / 2
    cropped = image.crop((round(inset * width), round(inset * height),
                          round((1 - inset) * width), round((1 - inset) * height)))
    for view in (image, cropped):
        if view.width and view.height:
            for angle in (0, 90, 180, 270):
                yield fingerprint(view.rotate(angle, expand=True))


def geometric_match(left, right):
    def features(image):
        gray = image.convert("L")
        gray.thumbnail((RULES["orb_side_max"],) * 2)
        pts, desc = cv2.ORB_create(nfeatures=RULES["orb_features"]).detectAndCompute(np.asarray(gray), None)
        return pts, desc, gray.width * gray.height

    p, a, area_a = features(left)
    q, b, area_b = features(right)
    if a is None or b is None or min(len(a), len(b)) < RULES["min_inliers"]:
        return False
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a, b, k=2)
    kept = [m for m, n in matches if m.distance < RULES["orb_ratio"] * n.distance]
    if len(kept) < RULES["min_inliers"]:
        return False
    x = np.float32([p[m.queryIdx].pt for m in kept])
    y = np.float32([q[m.trainIdx].pt for m in kept])
    cv2.setRNGSeed(RULES["seed"])
    transform, mask = cv2.estimateAffinePartial2D(x, y, method=cv2.RANSAC,
                                                  ransacReprojThreshold=RULES["ransac_pixels"])
    if transform is None or mask is None:
        return False
    good = mask.ravel().astype(bool)
    return (good.sum() >= RULES["min_inliers"] and good.mean() >= RULES["min_inlier_fraction"]
            and len(np.unique(y[good], axis=0)) >= RULES["min_inliers"]
            and min(cv2.contourArea(cv2.convexHull(x[good])) / area_a,
                    cv2.contourArea(cv2.convexHull(y[good])) / area_b) >= RULES["min_overlap_hull_fraction"])


def related(left, right):
    if left.size == right.size and left.tobytes() == right.tobytes():
        return True
    if not any((a ^ b).bit_count() <= RULES["hash_hamming_max"] for a in signatures(left) for b in signatures(right)):
        return False
    a = np.asarray(left.resize((64, 64)), dtype=float).ravel()
    for angle in (0, 90, 180, 270):
        view = right.rotate(angle, expand=True)
        if abs(np.log((left.width / left.height) / (view.width / view.height))) > RULES["log_aspect_tolerance"]:
            continue
        b = np.asarray(view.resize((64, 64)), dtype=float).ravel()
        if (min(a.std(), b.std()) >= RULES["pixel_min_std"] and np.abs(a - b).mean() <= RULES["pixel_mae_max"]
                and np.corrcoef(a, b)[0, 1] >= RULES["pixel_correlation_min"]):
            return True
    return bool(geometric_match(left, right))


def fixtures(images):
    counts = dict(exact=0, resize=0, reencode=0, rotation=0, center_crop=0, tile_shuffle_flags=0)
    positives = ("exact", "resize", "reencode", "rotation", "center_crop")
    for image in images:
        w, h = image.size
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=55)
        variants = (image.copy(), image.resize((max(1, w // 2), max(1, h // 2))), decode(buffer.getvalue()),
                    image.rotate(90, expand=True), image.crop((w // 10, h // 10, w-w // 10, h-h // 10)))
        for key, sample in zip(positives, variants):
            counts[key] += int(related(image, sample))
        square = image.resize((256, 256))
        data = np.asarray(square).reshape(4, 64, 4, 64, 3)
        shuffled = Image.fromarray(data[::-1, :, ::-1, :, :].reshape(256, 256, 3))
        counts["tile_shuffle_flags"] += int(related(square, shuffled))
    check(counts["exact"] == len(images) and all(counts[k] >= max(1, len(images) * .75)
          for k in ("resize", "reencode", "rotation")), f"Detector fixture floor failed: {counts}")
    check(counts["tile_shuffle_flags"] == 0, f"Detector accepted shuffled fixtures: {counts}")
    return dict(sample_size=len(images), counts=counts, crop_is_coverage_only=True)


def run(store, lock):
    _, _, marker = store.marker(lock, "p3_lock")
    store.dataset = marker["dataset_fingerprint"]
    plan = store.json(lock, "body.json", "p3_lock")
    dataset = plan["dataset"]
    data = store.json(dataset, "dataset.json", "stage1_dataset")
    partitions = store.json(dataset, "splits.json", "stage1_dataset")
    membership = {image: role for role, ids in partitions.items() for image in ids}
    check({k: len(v) for k, v in partitions.items()} == SPLITS and len(membership) == 3600
          and partitions["CONFIRM"] == plan["ids"], "Image split inventory differs")
    paths = {}
    records = store.rows(dataset, "records.jsonl")
    views = set()
    for row in records:
        image = row["image_id"]
        key = image, row["language"]
        entry = row["image_path"], row["image_sha256"]
        check(row["split"] == membership.get(image) and key not in views
              and entry[0] == f"{data['source_artifact']}/images/{image}.jpg"
              and paths.setdefault(image, entry) == entry, "Image record lineage differs")
        views.add(key)
    check(set(paths) == set(membership) and len({digest for _, digest in paths.values()}) == 3600
          and views == {(image, lang) for image in membership for lang in store.protocol["languages"]},
          "Incomplete image views")
    attribution = within(store.root, data["source_artifact"] + "/image_attributions.csv")
    attribution_hash = file_sha256(attribution)
    check(attribution_hash == SOURCES["image_attributions.csv"][1], "Attribution hash differs")
    with attribution.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    attribution_ids = [r["ImageID"].strip().lower() for r in rows]
    check(len(set(attribution_ids)) == len(attribution_ids), "Duplicate attribution ID")
    covered = set(attribution_ids) & membership.keys()
    chosen = set(partitions["FIT"][:24])
    decoded = {}
    failures = []
    for i, (image, (path, digest)) in enumerate(sorted(paths.items()), 1):
        try:
            payload = within(store.root, path).read_bytes()
            check(hashlib.sha256(payload).hexdigest() == digest, "Image SHA-256 differs")
            rgb = decode(payload)
            if image in chosen:
                decoded[image] = rgb
        except (ValueError, OSError) as exc:
            failures.append(dict(image=image, problem=str(exc)))
        if i % 300 == 0:
            print(f"Checked {i}/3600 images", flush=True)
    if failures:
        print(json.dumps(dict(image_failures=failures)), flush=True)
        raise RuntimeError("Image inventory verification failed")
    check(len(decoded) == len(chosen), "Incomplete fixture sample")
    report = dict(schema="postlim.related_image_rules.v1", p3_lock=lock, dataset=dataset,
                  split_counts=SPLITS, verified_images=len(paths), attribution_sha256=attribution_hash,
                  attribution_columns=fields, attribution_joined=len(covered),
                  attribution_missing=sorted(membership.keys()-covered),
                  fixtures=fixtures([decoded[i] for i in sorted(decoded)]), fixture_ids=sorted(chosen),
                  matching=RULES, versions=dict(opencv=cv2.__version__, numpy=np.__version__, pillow=pillow_version),
                  worker_sha256=file_sha256(Path(__file__)),
                  grouping=dict(near_duplicate="Verified visual overlap. Prevent weak transitive bridges.",
                                event="Explicit occurrence cue with independent corroboration. Unverified candidates stay separate."),
                  sensitivity=dict(cross_split="Exclude CONFIRM members linked to FIT, DEV-S, DEV-C or SCREEN.",
                                   within_confirm="Resample groups with replacement, with all other images singleton groups.",
                                   combined="Apply both rules when both triggers occur.", bootstrap_seed=RULES["seed"],
                                   locked_inference=plan["inference"], locked_design=plan["design"], primary=plan["primary"]),
                  probe_scores_opened=False)
    meta = run_metadata(KIND, store.protocol, marker["code_commit"], store.dataset, "persistent-drive")
    meta["upstream_artifacts"] = [lock, dataset]
    folder = publish(store.root, f"postlim/p4/related-images/stage1/{meta['run_id']}", meta,
                     {"body.json": json_bytes(report)})
    reader = Store(store.root, store.protocol)
    ref = reader.ref(folder / "_COMPLETE.json")
    check(reader.json(ref, "body.json", KIND) == report, "Audit receipt readback differs")
    print("Fixture coverage:", json.dumps(report["fixtures"]), flush=True)
    print("RELATED_IMAGE_RULES =", json.dumps(ref), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--lock", type=json.loads, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    protocol = json.loads((ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
    run(Store(phase1_root(args.phase1_root), protocol), args.lock)


if __name__ == "__main__":
    main()

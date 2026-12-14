"""Freeze score-blind image groups and route the XM3600 sensitivity analysis."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, combinations_with_replacement
import json
from pathlib import Path

from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.stage2.schema import check
from src.stage3.artifacts import Store


ROOT = Path(__file__).resolve().parents[2]
KIND = "related_image_groups"
PAIR_KIND = "related_image_pairs"
RULE_KIND = "related_image_rules"
SPLITS = {"FIT": 2160, "DEV-S": 180, "DEV-C": 180, "SCREEN": 360, "CONFIRM": 720}
ORDER = {split: i for i, split in enumerate(SPLITS)}
STATUSES = ("verified_visual", "unresolved", "rejected_visual")
PAIR_CUES = {"shared_original_md5", "shared_original_url", "shared_landing_url", "shared_title_and_author"}
ALL_CUES = PAIR_CUES | {"shared_author", "shared_title"}


def split_key(roles):
    return "/".join(sorted(roles, key=ORDER.__getitem__))


def validate_pair_evidence(rows, provenance, membership, body, rules):
    pairs = {}
    statuses = defaultdict(Counter)
    for row in rows:
        a, b = row["images"]
        key = a, b
        check(a in membership and b in membership and a < b and key not in pairs
              and row["splits"] == [membership[a], membership[b]], "Invalid pair ID or split roles")
        status, evidence, cues = row["status"], row["evidence"], row["cues"]
        check(cues == sorted(set(cues)) and set(cues) <= PAIR_CUES, "Invalid pair cues")
        if status == "verified_visual":
            check(isinstance(evidence, dict) and row["reason"] is None, "Verified pair lacks visual evidence")
            method, distance = evidence["method"], evidence["hash_hamming"]
            check(method in ("identical_decoded_rgb", "pixel_agreement", "geometric_overlap"),
                  "Unknown visual verifier")
            check((distance is None and method == "identical_decoded_rgb")
                  or (type(distance) is int and 0 <= distance <= rules["hash_hamming_max"]),
                  "Visual candidate falls outside the frozen hash cutoff")
            if method == "pixel_agreement":
                check(evidence["rotation"] in (0, 90, 180, 270)
                      and 0 <= evidence["mae"] <= rules["pixel_mae_max"]
                      and rules["pixel_correlation_min"] <= evidence["correlation"] <= 1.000000000001
                      and evidence["min_std"] >= rules["pixel_min_std"]
                      and 0 <= evidence["log_aspect_difference"] <= rules["log_aspect_tolerance"],
                      "Pixel verification thresholds were not met")
            if method == "geometric_overlap":
                check(evidence["frozen_orb_pass"] is True, "Geometry verification did not pass")
        else:
            check(status == "unresolved" and evidence is None and cues
                  and row["reason"] == "provenance_cue_without_verified_visual_link",
                  "Invalid unresolved linkage")
        statuses[split_key(row["splits"])][status] += 1
        pairs[key] = row

    pair_cues = defaultdict(set)
    group_keys = set()
    for group in provenance:
        cue = group["cue"]
        images = group["images"]
        key = cue, tuple(images)
        check(cue in ALL_CUES and len(images) >= 2 and images == sorted(set(images))
              and set(images) <= membership.keys(), "Invalid provenance cue group")
        # Distinct URLs or metadata values may yield the same cue and member list.
        if cue in PAIR_CUES and key not in group_keys:
            for pair in combinations(images, 2):
                pair_cues[pair].add(cue)
        group_keys.add(key)
    check(dict(pair_cues) == {key: set(row["cues"]) for key, row in pairs.items() if row["cues"]},
          "Pair and provenance cue inventories differ")

    coverage = body["coverage"]
    sizes = Counter(membership.values())
    split_pairs = list(combinations_with_replacement(SPLITS, 2))
    check(set(coverage["by_split"]) == {split_key(pair) for pair in split_pairs},
          "Missing or extra split-pair summaries")
    totals = Counter()
    for a, b in split_pairs:
        key = split_key((a, b))
        counts = coverage["by_split"][key]
        expected = sizes[a] * sizes[b] if a != b else sizes[a] * (sizes[a] - 1) // 2
        listed_visual, unresolved = (statuses[key][status] for status in STATUSES[:2])
        check(set(counts) == {*STATUSES, "visual_candidates", "provenance_candidates", "fingerprint_compared"}
              and all(type(x) is int and x >= 0 for x in counts.values())
              and counts["fingerprint_compared"] == expected
              and counts["verified_visual"] == listed_visual and counts["unresolved"] == unresolved,
              "Split-pair counts differ")
        total = sum(counts[status] for status in STATUSES)
        found, rejected = counts["visual_candidates"], counts["rejected_visual"]
        check(listed_visual + rejected <= found <= total <= expected, "Invalid visual candidate accounting")
        totals.update(counts)
    cue_counts = Counter(split_key((membership[a], membership[b])) for a, b in pair_cues)
    check(all(counts["provenance_candidates"] == cue_counts[key]
              for key, counts in coverage["by_split"].items()), "Provenance counts differ")
    check(dict(+totals) == coverage["totals"]
          and totals["fingerprint_compared"] == coverage["fingerprint_pairs"] == 6_478_200
          and sum(totals[s] for s in STATUSES) == coverage["unique_candidates"]
          and max(coverage["fingerprint_candidates"], coverage["decoded_equality_candidates"])
          <= totals["visual_candidates"] <= coverage["fingerprint_candidates"] + coverage["decoded_equality_candidates"]
          and coverage["images"] == len(membership), "Stage 2 coverage totals differ")
    event = body["event_audit"]
    check(event["explicit_event_field_available"] is False and event["corroborated_event_pairs"] == 0
          and event["unresolved_cue_groups"] == len(provenance), "Stage 2 same-event evidence differs")
    return pairs


def bind(store, reference):
    _, _, marker = store.marker(reference, PAIR_KIND)
    store.dataset = marker["dataset_fingerprint"]
    body = store.json(reference, "body.json", PAIR_KIND)
    rules_ref, lock, dataset = body["rules"], body["p3_lock"], body["dataset"]
    _, _, rules_marker = store.marker(rules_ref, RULE_KIND)
    rules = store.json(rules_ref, "body.json", RULE_KIND)
    check(body["schema"] == "postlim.related_image_pairs.v1"
          and rules["schema"] == "postlim.related_image_rules.v1"
          and body["probe_scores_opened"] is False and rules["probe_scores_opened"] is False
          and marker["upstream_artifacts"] == [rules_ref, lock, dataset]
          and rules_marker["upstream_artifacts"] == [lock, dataset]
          and rules["p3_lock"] == lock and rules["dataset"] == dataset
          and body["matching"] == rules["matching"] and body["versions"] == rules["versions"]
          and body["frozen_worker_sha256"] == rules["worker_sha256"],
          "Stage 1 and Stage 2 lineage differs")
    check(set(marker["files"]) == {"body.json", "pairs.jsonl", "provenance.jsonl"},
          "Unexpected Stage 2 receipt payload inventory")
    lock_body = store.json(lock, "body.json", "p3_lock")
    partitions = store.json(dataset, "splits.json", "stage1_dataset")
    members = {image: split for split, images in partitions.items() for image in images}
    check(lock_body["dataset"] == dataset and partitions["CONFIRM"] == lock_body["ids"]
          and {key: len(ids) for key, ids in partitions.items()} == rules["split_counts"] == SPLITS
          and len(members) == rules["verified_images"] == 3600
          and rules["sensitivity"]["locked_inference"] == lock_body["inference"]
          and body["event_audit"]["attribution_rows"] == rules["attribution_joined"],
          "Stage 1 inventory or sensitivity rules differ from the frozen lock")
    rows = store.rows(reference, "pairs.jsonl")
    provenance = store.rows(reference, "provenance.jsonl")
    pairs = validate_pair_evidence(rows, provenance, members, body, rules["matching"])
    return marker, body, rules, members, partitions["CONFIRM"], pairs


def complete_link(ids, edges):
    """Merge deterministically only where the union has every pair verified."""
    clusters = {image: {image} for image in ids}
    owners = {image: image for image in ids}
    for a, b in sorted(edges):
        left, right = owners[a], owners[b]
        if left == right:
            continue
        if all(tuple(sorted((i, j))) in edges for i in clusters[left] for j in clusters[right]):
            keep, drop = sorted((left, right))
            for image in clusters[drop]:
                owners[image] = keep
            clusters[keep].update(clusters.pop(drop))
    groups = [sorted(cluster) for _, cluster in sorted(clusters.items())]
    check(sorted(i for group in groups for i in group) == sorted(ids), "Group partition is incomplete")
    between = [list((a, b)) for a, b in sorted(edges) if owners[a] != owners[b]]
    return groups, between


def make_partition(ids, edges, membership):
    groups, between = complete_link(ids, edges)
    return dict(
        groups=[dict(group_id=sha256(json_bytes(group)).hexdigest(), members=group,
                     splits=[membership[image] for image in group],
                     verified_pairs=[list(pair) for pair in combinations(group, 2)])
                for group in groups],
        between_group_links=between,
        largest_group=max(map(len, groups), default=0),
        nonsingleton_count=sum(len(group) > 1 for group in groups),
    )


def route(membership, confirm, pairs):
    confirm_set = set(confirm)
    edges = {pair for pair, row in pairs.items() if row["status"] == "verified_visual"}
    within = {pair for pair in edges if confirm_set.issuperset(pair)}
    exposure = defaultdict(dict)
    for pair in sorted(edges):
        inside = confirm_set.intersection(pair)
        if len(inside) == 1:
            image, = inside
            earlier, = set(pair) - inside
            exposure[image][earlier] = membership[earlier]
    exclusions = [dict(image=image, links=[dict(image=early, split=role)
                                           for early, role in sorted(exposure[image].items())])
                  for image in confirm if image in exposure]
    retained = [image for image in confirm if image not in exposure]
    confirm_partition = make_partition(confirm, within, membership)
    combined = None
    if exposure and within:
        retained_set = set(retained)
        combined = make_partition(retained, {edge for edge in within if retained_set.issuperset(edge)}, membership)
    jobs = [name for name, condition in (("exclude_cross_split", exposure), ("cluster_confirm", within),
                                        ("combined", exposure and within)) if condition]
    role_counts = Counter(role for linked in exposure.values() for role in set(linked.values()))
    check(len(retained) + len(exclusions) == len(confirm)
          and bool(confirm_partition["nonsingleton_count"]) == bool(within), "Routing counts do not reconcile")
    return dict(
        decision="run_sensitivities" if jobs else "audit_only_stop",
        jobs=jobs, confirm_ids=confirm, exclusions=exclusions, retained_confirm_ids=retained,
        exclusion_counts_by_role={role: role_counts[role] for role in SPLITS if role != "CONFIRM"},
        partitions=dict(all_images=make_partition(sorted(membership), edges, membership),
                        confirm=confirm_partition, combined=combined),
        counts=dict(verified_links=len(edges), unresolved_pairs=len(pairs) - len(edges),
                    within_confirm_links=len(within), cross_split_confirm_links=sum(map(len, exposure.values())),
                    excluded_confirm_images=len(exclusions), retained_confirm_images=len(retained)),
    )


def run(store, reference):
    marker, pair_body, rules, membership, confirm, pairs = bind(store, reference)
    decisions = route(membership, confirm, pairs)
    body = dict(schema="postlim.related_image_groups.v1", pairs=reference, rules=pair_body["rules"],
                p3_lock=pair_body["p3_lock"], dataset=pair_body["dataset"], routing=decisions,
                coverage=pair_body["coverage"], event_audit=pair_body["event_audit"],
                sensitivity=dict(policy=rules["sensitivity"], draws=20_000, cluster_rng="NumPy PCG64",
                                 exclusion_weights="original_paired_weights_with_excluded_columns_zero",
                                 cluster_order="lexicographic_by_first_member",
                                 cluster_weights="uniform_cluster_multiplicities_shared_by_members"),
                worker_sha256=file_sha256(Path(__file__)), probe_scores_opened=False)
    meta = run_metadata(KIND, store.protocol, marker["code_commit"], store.dataset, "persistent-drive")
    meta["upstream_artifacts"] = [reference, body["rules"], body["p3_lock"], body["dataset"]]
    folder = publish(store.root, f"postlim/p4/related-images/stage3/{meta['run_id']}", meta,
                     {"body.json": json_bytes(body)})
    reader = Store(store.root, store.protocol)
    receipt = reader.ref(folder / "_COMPLETE.json")
    check(reader.json(receipt, "body.json", KIND) == body, "Stage 3 grouping receipt readback differs")
    print(json.dumps(dict(event="related_image_stage3_passed", decision=decisions["decision"],
                          jobs=decisions["jobs"], counts=decisions["counts"],
                          exclusion_counts_by_role=decisions["exclusion_counts_by_role"],
                          within_confirm_between_group_links=len(decisions["partitions"]["confirm"]["between_group_links"]),
                          event_audit=body["event_audit"])), flush=True)
    print("RELATED_IMAGE_GROUPS =", json.dumps(receipt), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--pairs", type=json.loads, required=True)
    args = parser.parse_args()
    protocol = json.loads((ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
    run(Store(phase1_root(args.phase1_root), protocol), args.pairs)


if __name__ == "__main__":
    main()

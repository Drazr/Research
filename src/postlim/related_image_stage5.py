"""Verify and publish the audit-only closeout for the XM3600 related-image audit."""

import argparse
from collections import Counter
import json
from pathlib import Path

from src.common.data import json_bytes, run_metadata
from src.common.storage import file_sha256, phase1_root, publish
from src.postlim import related_image_stage3 as grouping
from src.stage2.schema import check
from src.stage3.artifacts import Store


KIND = "related_image_closeout"
IDENTITY_CUES = {"shared_original_md5", "shared_original_url"}


def summarize_pairs(pairs):
    verified = []
    unresolved = []
    for pair in sorted(pairs):
        row = pairs[pair]
        (verified if row["status"] == "verified_visual" else unresolved).append(row)
    touches_confirm = [row for row in unresolved if "CONFIRM" in row["splits"]]
    identity = [row for row in touches_confirm if IDENTITY_CUES.intersection(row["cues"])]
    return dict(
        verified_pairs=verified, unresolved_pairs=len(unresolved),
        unresolved_by_split=dict(Counter(grouping.split_key(row["splits"]) for row in unresolved)),
        unresolved_touching_confirm=len(touches_confirm),
        cue_counts={cue: dict(all_pairs=sum(cue in row["cues"] for row in unresolved),
                              touching_confirm=sum(cue in row["cues"] for row in touches_confirm))
                    for cue in sorted(grouping.PAIR_CUES)},
        unresolved_confirm_source_identity_pairs=identity,
    )


def load_closeout(store, reference):
    _, _, marker = store.marker(reference, grouping.KIND)
    store.dataset = marker["dataset_fingerprint"]
    body = store.json(reference, "body.json", grouping.KIND)
    check(body["schema"] == "postlim.related_image_groups.v1" and body["probe_scores_opened"] is False
          and marker["upstream_artifacts"] == [body["pairs"], body["rules"], body["p3_lock"], body["dataset"]]
          and body["worker_sha256"] == file_sha256(Path(grouping.__file__)),
          "Stage 3 lineage or grouping worker differs")
    _, pair_body, rules, membership, confirm, pairs = grouping.bind(store, body["pairs"])
    check(all(body[key] == pair_body[key] for key in ("rules", "p3_lock", "dataset", "coverage", "event_audit"))
          and body["sensitivity"]["policy"] == rules["sensitivity"], "Stage 3 audit evidence differs")
    routing = grouping.route(membership, confirm, pairs)
    check(body["routing"] == routing, "Stage 3 routing differs from verified pair evidence")
    check(routing["decision"] == "audit_only_stop" and routing["jobs"] == [] and routing["exclusions"] == []
          and routing["retained_confirm_ids"] == confirm and len(confirm) == 720
          and routing["partitions"]["confirm"]["largest_group"] == 1,
          "This closeout requires the audit-only route with all 720 CONFIRM images retained")
    return marker, body, rules, summarize_pairs(pairs)


def report_markdown(body):
    summary = body["pair_summary"]
    coverage = body["coverage"]
    counts = body["routing_counts"]
    event = body["event_audit"]
    identity = summary["unresolved_confirm_source_identity_pairs"]
    lines = [
        "# XM3600 related-image audit",
        "",
        f"The score-blind audit fingerprinted {coverage['images']:,} images and compared "
        f"{coverage['fingerprint_pairs']:,} unordered pairs. It found no verified visual link "
        "within CONFIRM or between CONFIRM and earlier splits under the frozen detector. "
        f"All {counts['retained_confirm_images']:,} CONFIRM images remain in the full anchor, "
        "and the frozen H3 eligibility mask still applies. The audit did not trigger exclusions or cluster resampling.",
        "",
        f"Verified visual links outside CONFIRM: {len(summary['verified_pairs'])}.",
    ]
    for row in summary["verified_pairs"]:
        key = grouping.split_key(row["splits"])
        lines.append(f"- `{' / '.join(row['images'])}` in {key}, verified by `{row['evidence']['method']}`.")
    lines.extend([
        "",
        f"Attribution covered {event['attribution_rows']:,} images. The audit logged "
        f"{summary['unresolved_pairs']:,} unresolved pairs, of which "
        f"{summary['unresolved_touching_confirm']:,} touched CONFIRM, and "
        f"{event['unresolved_cue_groups']:,} attribution cue groups. Cue groups can overlap.",
        "",
        "| Unresolved pair cue | All pairs | Touching CONFIRM |",
        "|---|---:|---:|",
    ])
    for cue, count in summary["cue_counts"].items():
        lines.append(f"| `{cue}` | {count['all_pairs']} | {count['touching_confirm']} |")
    lines.extend(["", f"Unresolved source-identity pairs touching CONFIRM: {len(identity)}."])
    for row in identity:
        lines.append(f"- `{' / '.join(row['images'])}` in {grouping.split_key(row['splits'])}, "
                     f"with `{' / '.join(sorted(IDENTITY_CUES.intersection(row['cues'])))}` and no verified visual link.")
    lines.extend([
        "",
        "The attribution table lacks an explicit event identifier. Dependence among distinct photos of the same event, "
        "links missed by the detector, and backbone pretraining overlap remain possible.",
        "",
    ])
    return "\n".join(lines)


def run(store, reference):
    marker, audit, rules, summary = load_closeout(store, reference)
    body = dict(
        schema="postlim.related_image_closeout.v1", groups=reference, pairs=audit["pairs"], rules=audit["rules"],
        p3_lock=audit["p3_lock"], dataset=audit["dataset"],
        decision="audit_only_stop", sensitivity_runs=[], stage4_skipped=True, probe_scores_opened=False,
        routing_counts=audit["routing"]["counts"], coverage=audit["coverage"], event_audit=audit["event_audit"],
        pair_summary=summary, detector=dict(matching=rules["matching"], fixtures=rules["fixtures"],
                                            versions=rules["versions"], worker_sha256=rules["worker_sha256"]),
        worker_sha256=file_sha256(Path(__file__)),
    )
    report = report_markdown(body)
    payloads = {"body.json": json_bytes(body), "report.md": report.encode("utf-8")}
    meta = run_metadata(KIND, store.protocol, marker["code_commit"], store.dataset, "persistent-drive")
    meta["upstream_artifacts"] = [reference, body["pairs"], body["rules"], body["p3_lock"], body["dataset"]]
    folder = publish(store.root, f"postlim/p4/related-images/stage5/{meta['run_id']}", meta, payloads)
    reader = Store(store.root, store.protocol)
    result = reader.ref(folder / "_COMPLETE.json")
    check(all(reader.payload(result, name, KIND) == payload for name, payload in payloads.items()),
          "Audit closeout readback differs")
    print(report, flush=True)
    print("RELATED_IMAGE_CLOSEOUT =", json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", required=True)
    parser.add_argument("--groups", type=json.loads, required=True)
    args = parser.parse_args()
    protocol = json.loads((grouping.ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
    run(Store(phase1_root(args.phase1_root), protocol), args.groups)


if __name__ == "__main__":
    main()

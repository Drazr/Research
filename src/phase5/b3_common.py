"""Read the frozen B2 inventory and compute paired SCREEN metrics on CPU."""
from functools import cached_property, lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from src.common.contracts import fingerprint
from src.common.storage import file_sha256
from src.stage2.schema import check, plain
from src.stage4.metrics import bootstrap_binary_metrics, bootstrap_counts
from src.stage4.plan import load_bootstrap
from src.stage4.predictions import load_prediction_block

from . import prompts
from .a2_common import interval
from .b2_run import CHUNK_KIND, FEATURE_KIND, behavior_requests, canonical_requests, dataset_rows, verify_chunk
from .contracts import GATES, LANGUAGES, MODELS
from .stage2 import cli, load_plan, publish_body, receipt, verify_output

CONTEXTS = (*LANGUAGES, "image_only")
RANK = ("auroc", "ap", "brier", "nll")
AYA_SCREEN = {
    "path": "predictions/postlim/p1b/aya/107e4339c6adc179/9a34566390f19879/indexes/"
            "20261122T032503Z-4004bcdaaca14c2db4aa47b0165dd507/_COMPLETE.json",
    "sha256": "d26fc37b04d29dd071dc6e7493f2120a41d124840f7d7c4ff87d8e05a6332512",
}


def summarize(metrics):
    return {name: interval(values) for name, values in metrics.items()}


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)


def paired_ratio(counts, numerator, denominator):
    return ratio(counts @ numerator.astype(float), counts @ denominator.astype(float))


def score_arrays(y, logits, known, counts, *, minimum=GATES["class_min"]):
    panels, supports = [], []
    for target, score, mask in zip(y.T, logits.T, known.T, strict=True):
        pos, neg = int(target[mask].sum()), int((1 - target[mask]).sum())
        panel = bootstrap_binary_metrics(target, expit(score), mask, counts)
        panels.append({k: panel[k] if min(pos, neg) >= minimum else np.full(len(counts), np.nan)
                       for k in RANK})
        supports.append(dict(positive=pos, negative=neg))
    return {k: np.mean([p[k] for p in panels], axis=0) for k in RANK}, panels, supports


def visual_oof(ctx, matrix):
    from src.stage3.engine import fit_heads, statistics, transform

    folds = np.arange(len(ctx.ids)) % 5
    scores = np.empty(ctx.y.shape, dtype=float)
    estimable = np.ones(len(ctx.primary), dtype=bool)
    for fold in range(5):
        test = folds == fold
        train = ~test
        weight = np.ones(int(train.sum()))
        stats = statistics(matrix[train], weight)
        coef, bias, valid, _ = fit_heads(transform(matrix[train], stats), ctx.y_full[train],
                                          ctx.known_full[train], weight, 1.0)
        scores[test] = transform(matrix[test], stats) @ coef[ctx.primary].T + bias[ctx.primary]
        estimable &= valid[ctx.primary]
    return scores, estimable


class Lane:
    def __init__(self, root, plan, model, *, roles=("FIT", "SCREEN")):
        self.store, self.ref, self.plan, _ = load_plan(root, "b", plan)
        self.model = model
        self.common = self.plan["common"]
        self.ids = self.common["ids"]["SCREEN"]
        self.categories = self.common["categories"]
        self.catalog = self.store.protocol["category_order"]
        self.primary = [self.catalog.index(cat) for cat in self.categories]
        self.inputs = [self.ref]
        self.index = {iid: i for i, iid in enumerate(self.ids)}
        self.columns = {cat: i for i, cat in enumerate(self.categories)}
        self.rows, self.targets = dataset_rows(self.store, self.common, set(roles))
        if "SCREEN" not in roles:
            return
        table = np.asarray([[self.targets[i][c] for c in self.catalog] for i in self.ids], dtype=object)
        self.known_full = table != None
        self.y_full = np.where(self.known_full, table, 0).astype(np.int8)
        self.known = self.known_full[:, self.primary]
        self.y = self.y_full[:, self.primary]

    @cached_property
    def binding(self):
        _, _, _, binding = load_plan(self.store.root, "b", self.ref, binding=True)
        self.inputs.append(self.common["stage4_release"])
        return binding

    @cached_property
    def counts(self):
        draws = load_bootstrap(self.binding.stage4_plan)
        check(list(self.binding.stage4_plan["screen_ids"]) == self.ids, "SCREEN bootstrap order differs")
        check(draws.shape == (GATES["draws"], len(self.ids)), "Wrong SCREEN draw inventory")
        return np.vstack((np.ones(len(self.ids), dtype=np.int64), bootstrap_counts(draws, len(self.ids))))

    def read(self, ref, worker, selected=None, sites=(), *, planned_requests=None):
        identity = dict(plan_ref=self.ref, plan_sha256=self.ref["sha256"], worker=worker, model=self.model,
                        confirm_excluded=True)
        schema = dict(identity, schema="phase5.b2.release.v1")
        top = verify_output(self.store, ref, "p5_b2_release", schema)
        fields = ["source_sha256", "config_identity", "attention_status"]
        fields.extend(k for k in ("runtime_gpu", "visual_backend", "weight_offload") if k in top)
        version = {k: top[k] for k in fields}
        smoke_fields = {k: top[k] for k in ("source_sha256", "config_identity")}
        smoke = verify_output(self.store, top["smoke_ref"], "p5_b2_smoke",
                              dict(identity, **smoke_fields, scope="FIT", schema="phase5.b2.smoke.v1"))
        check(smoke["attention_status"] == top["attention_status"], "B2 attention capability differs")
        behavior = worker in ("e35", "e38")
        if planned_requests is not None:
            check(behavior and selected and set(planned_requests) == set(selected), "Invalid scoped B2 requests")
            requests = planned_requests
        elif behavior:
            requests = behavior_requests(self.plan, worker, self.rows, self.targets)
        else:
            requests, extra = canonical_requests(self.store, self.plan, worker, self.rows)
            self.inputs.extend(extra)
        inventory = {"fit", "screen_cued"} if worker == "e38" else {"neutral", "image_only", "joint"}
        check(set(top["components"]) == (inventory if behavior else set(requests)), "Wrong B2 component coverage")
        self.inputs.extend([ref, top["smoke_ref"]])
        result = {}
        for component in selected or requests:
            jobs = requests[component]
            keys = [job.key for job in jobs]
            component_ref = top["components"][component]
            body = verify_output(self.store, component_ref, "p5_b2_release",
                                 dict(schema, **version, component=component, smoke_ref=top["smoke_ref"],
                                      row_count=len(jobs), row_inventory=fingerprint(keys)))
            self.inputs.append(component_ref)
            records, vectors = {}, {}
            offset = 0
            step = 256 if behavior else 128
            for part in body["chunks"]:
                subset = jobs[offset:offset + step]
                expected_keys = keys[offset:offset + step]
                check(bool(subset), "Extra B2 chunk")
                descriptor = dict(identity, **version, schema="phase5.b2.chunk.v1", component=component,
                                  chunk=offset, row_inventory=fingerprint(expected_keys))
                feature_rows = None
                if behavior:
                    feature_rows = {}
                    for i, request in enumerate(subset):
                        if request.category and request.condition == "image_caption":
                            feature_rows.setdefault("pre_answer", []).append(i)
                        if request.visual:
                            feature_rows.setdefault("visual", []).append(i)
                verify_chunk(self.store, part, descriptor, expected_keys, feature_rows)
                chunk = self.store.json(part, "body.json", CHUNK_KIND)
                for request, row in zip(subset, chunk["rows"], strict=True):
                    if behavior:
                        parsed = (prompts.parse_binary(row["raw_text"]) if request.category
                                  else prompts.parse_joint(row["raw_text"], self.categories))
                        check(row["cue"] == request.cue and row["parsed"] == parsed
                              and row["format_status"] == ("valid" if parsed is not None else "invalid"),
                              "B2 cue or format differs")
                        logits = row["logits"]
                        check((logits is None) == (row["options"] is None), "Incomplete constrained score")
                        if logits is not None:
                            check(np.isfinite(logits["yes_minus_no"])
                                  and logits["yes_minus_no"] == logits["Yes"] - logits["No"],
                                  "B2 log-odds differs")
                    records[tuple(row["key"])] = row
                for site, positions in chunk["feature_rows"].items():
                    if not (sites is None or site in sites):
                        continue
                    ref_array = chunk.get("feature_ref") or part
                    matrix = self.store.array(ref_array, site + ".npy", "<f4")
                    check(matrix.ndim == 2 and len(matrix) == len(positions), "Invalid B2 vector matrix")
                    vectors.setdefault(site, {}).update((tuple(expected_keys[i]), vector)
                                                         for i, vector in zip(positions, matrix, strict=True))
                offset += len(subset)
            check(offset == len(jobs) == len(records), "Truncated or duplicate B2 inventory")
            result[component] = records, vectors
        return result, top, smoke

    def binary_panel(self, rows, context):
        parsed = np.full(self.y.shape, np.nan)
        logits = np.full(self.y.shape, np.nan)
        for key, row in rows.items():
            split, iid, language, _, _, condition, cat, _ = key
            if split != "SCREEN" or (language or condition) != context:
                continue
            i, j = self.index[iid], self.columns[cat]
            if row["parsed"] is not None:
                parsed[i, j] = row["parsed"]
            if row["logits"] is not None:
                logits[i, j] = row["logits"]["yes_minus_no"]
        return parsed, logits

    @lru_cache(maxsize=12)
    def accepted(self, condition, context, pool):
        if self.model == "aya":
            check(condition == "image_caption", "Aya has only combined-input P1B reference scores here")
            return self.aya_all_scores()[pool, pool, context, context]
        stage4 = self.binding.stage4_plan
        site = (f"decoder:{self.common['midpoints'][self.model]}:{pool}" if condition != "image_only"
                else f"{pool}:None:visual_mean")
        language = None if condition == "image_only" else context
        group, = [gid for gid, g in stage4.fit["groups"].items()
                  if g["source"] == "vlm" and g["model"] == self.model and g["condition"] == condition
                  and g["site"] == site and g["language"] == language]
        bid, = [bid for bid, block in stage4["blocks"].items()
                if block["target_group"] == group and block["split"] == "SCREEN"]
        ref = plain(self.binding.stage4_release["predictions"][bid])
        self.inputs.append(ref)
        pred, = [p for p in load_prediction_block(stage4, ref, expected_block=bid).values()
                 if p.route["source_group"] == group]
        positions = {row["image_id"]: i for i, row in enumerate(pred.rows)}
        check(set(positions) == set(self.ids), "Accepted SCREEN image inventory differs")
        return pred.logits[[positions[i] for i in self.ids]][:, self.primary], pred.estimable[self.primary]

    @lru_cache(maxsize=1)
    def aya_all_scores(self):
        from src.postlim.p1b_stage2 import CELLS, CHUNK_KIND as SCORE_CHUNK, RELEASE_KIND
        release = self.store.json(AYA_SCREEN, "body.json", RELEASE_KIND)
        check(release["model"] == "aya" and release["confirm_excluded"] is True
              and release["screen_ids"] == self.ids, "Aya P1B SCREEN lineage differs")
        valid = np.asarray(release["estimable"], dtype=bool)
        heads = [tuple(v) for v in release["head_order"]]
        check(set(tuple(item["cell"]) for item in release["route_map"] if item["kind"] == "fresh") == set(CELLS),
              "Incomplete Aya P1B fresh-score route inventory")
        result = {k: [] for k in CELLS}
        order = []
        for ref in release["chunks"]:
            body = self.store.json(ref, "body.json", SCORE_CHUNK)
            ids = body["image_ids"]
            values = self.store.array(ref, "fresh_anchors.npy", "<f8", (len(body["fresh_cells"]), len(ids), 25))
            indices = {tuple(cell): axis for axis, cell in enumerate(body["fresh_cells"])}
            for cell in CELLS:
                result[cell].append(values[indices[cell]][:, self.primary])
            order.extend(ids)
        # P1B publishes its parity sample first, ahead of the remaining SCREEN batches.
        positions = {image_id: i for i, image_id in enumerate(order)}
        check(len(positions) == len(order) == len(self.ids) and set(positions) == set(self.ids),
              "Aya P1B score rows are missing, duplicate, or foreign")
        aligned = [positions[image_id] for image_id in self.ids]
        self.inputs.append(AYA_SCREEN)
        return {k: (np.concatenate(v)[aligned], valid[heads.index((k[0], k[2]))][self.primary])
                for k, v in result.items()}

    def aya_route_gaps(self):
        result = {}
        values = self.aya_all_scores()
        points = self.counts[:1]
        for pool in ("last_caption", "caption_mean"):
            gaps = {}
            for source, target in product(LANGUAGES, repeat=2):
                if source == target:
                    continue
                z, valid = values[pool, pool, source, target]
                diag, diagonal_valid = values[pool, pool, target, target]
                mask = self.known & valid & diagonal_valid
                scores = [score_arrays(self.y, logits, mask, points)[0]["auroc"][0] for logits in (diag, z)]
                if np.isfinite(scores).all():
                    gaps[source, target] = float(scores[0] - scores[1])
            result[pool] = gaps
        return result

    @cached_property
    def legacy_e31(self):
        from src.phase3.gpu_plan import load_phase3_gpu_plan
        from src.phase3.run_e39_e31 import KIND_ANALYSIS, reassemble_e39_e31_release

        record = self.plan["parity_references"]["e31"][self.model]
        check(record["status"] == "ready", "Canonical E31 reference unavailable")
        ref = record["value"]
        analysis = self.store.json(ref, "body.json", KIND_ANALYSIS)
        check(analysis["model"] == self.model and analysis["confirm_excluded"] is True, "Wrong E31 analysis")
        plan = load_phase3_gpu_plan(self.store.root, self.store.protocol, analysis["plan"])
        receipt = analysis["release"]
        data = reassemble_e39_e31_release(self.store.root, self.store.protocol, plan, self.model, receipt)
        check(list(data["screen_ids"]) == self.ids, "Canonical E31 SCREEN rows differ")
        self.inputs.extend([ref, analysis["plan"], receipt])
        return data["e31_visual"][data["midpoint_depth"]]

    def publish(self, name, result, *, kind=None, schema=None):
        owner = self.model
        module = "b3_aya_repr.py" if name == "aya_e31_e23" else f"b3_{name}.py"
        source = {filename: file_sha256(Path(__file__).with_name(filename))
                  for filename in ("b3_common.py", module)}
        meta = dict(result, schema=schema or f"phase5.b3.{name}.v1", plan_ref=self.ref,
                    model=owner, confirm_excluded=True, source_sha256=source)
        unique = list({r["path"]: r for r in self.inputs}.values())
        ref = publish_body(self.store, f"track_b/results/b3/{name}/{owner}",
                           kind or f"p5_b3_{name}_result", meta, unique)
        return ref


def worker_cli(description, release_args):
    parser = cli(description)
    parser.add_argument("--model", choices=MODELS, required=True)
    for arg, required in release_args:
        parser.add_argument("--" + arg, type=json.loads, required=required)
    return parser


def finish(ctx, name, result):
    ref = ctx.publish(name, result)
    receipt(f"P5_B3_{name.upper()}_{ctx.model.upper()}", ref)
    return ref

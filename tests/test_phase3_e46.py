import io
import json
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.common.contracts import ContractError, canonical_bytes, fingerprint
from src.common.storage import MARKER, file_sha256, new_run_id, publish
from src.phase3.prepare_e46 import (
    DEPTHS, DRAWS, E07_REPORTS, EXPECTED_SIZES, LANGUAGES, PANEL, POOLINGS, TARGETS, bind_cohorts,
)
from src.phase3.run_e46 import DECISION, EDGES, bootstrap_counts, measure, run


def npy(values):
    file = io.BytesIO()
    np.save(file, values, allow_pickle=False)
    return file.getvalue()


def fixture(root, unestimable=False):
    def put(kind, body=None, files=None, model_id=None):
        content = dict(files or {})
        if body is not None:
            content["body.json"] = canonical_bytes(body)
        run_id = new_run_id()
        folder = publish(root, f"fixture/{run_id}", {
            "kind": kind, "status": "passed", "run_id": run_id, "code_commit": "a" * 40,
            "protocol_fingerprint": "b" * 64, "dataset_fingerprint": "c" * 64,
            "model_fingerprint": model_id, "seeds": {}, "software_versions": {}, "upstream_artifacts": [],
        }, content)
        return {"path": (folder / MARKER).relative_to(root).as_posix(), "sha256": file_sha256(folder / MARKER)}

    categories = sorted(PANEL) + [f"other_{i}" for i in range(18)]
    primary = categories[:14]
    ids = [f"{i:016x}" for i in range(359)] + ["6a20677eee04fd08"]
    targets = {iid: [i % 2] * 7 + [0] * 18 for i, iid in enumerate(ids)}
    targets[ids[-1]][categories.index("plant.n.02")] = None
    dataset = put("stage1_dataset", files={"targets.jsonl": b"\n".join(
        canonical_bytes({"image_id": i, "split": "SCREEN", "values": y}) for i, y in targets.items())})
    changed = {(lang, draw): set() for lang, draw in product(LANGUAGES, DRAWS)}
    for draw in DRAWS:
        start = 0
        for pair, sizes in zip(combinations(TARGETS, 2), EXPECTED_SIZES):
            segment = ids[start:start + sizes[draw - 1]]
            if start == 0:
                segment[0] = ids[-1]  # Exercise the frozen unknown plant cell inside a scored cohort.
            for lang in pair:
                changed[lang, draw].update(segment)
            start += len(segment)
    resolutions = []
    for i, lang, draw in product(ids, LANGUAGES, DRAWS):
        differs = i in changed[lang, draw]
        resolutions.append({"image_id": i, "language": lang, "draw_key": draw, "split": "SCREEN",
                            "bucket": "changed_text_vs_draw0" if differs else "reuse",
                            "draw0_caption_id": i + lang, "draw0_text_sha256": "original",
                            "selected_caption_id": i + lang + str(draw) if differs else i + lang,
                            "selected_text_sha256": "alternate" if differs else "original"})
    audit = put("phase2_e07_audit", {"dataset_ref": dataset, "confirm_excluded": True,
                                    "verdict": "passed_restricted", "draw0_verified": True},
                {"draw_resolutions.jsonl": b"\n".join(map(canonical_bytes, resolutions))})
    cohorts, views = bind_cohorts(ids, categories, primary, targets, resolutions)
    routes = [{"source_group": f"group-{s}"} for s in reversed(LANGUAGES)]
    ordinary = {r["source_group"]: {"selection": "fixture", "candidate": "fixture", "C": 1.0} for r in routes}
    blocks = {f"{pool}/{lang}": {"split": "SCREEN", "routes": routes} for pool, lang in product(POOLINGS, TARGETS)}
    draws = np.random.default_rng(9).integers(0, 360, (2000, 360), dtype=np.dtype("<i8"))
    draws_file = npy(draws)
    stage4 = put("stage4_plan", {"schema": "stage4.plan.v1", "identity": "stage4-test", "categories": categories,
                                "screen_ids": ids, "primary": primary, "ordinary": ordinary, "blocks": blocks},
                 {"bootstrap.npy": draws_file})
    phase2 = {"path": "fixture/phase2/_COMPLETE.json", "sha256": "8" * 64}
    model_id = "d" * 64
    inventories = {pool: {} for pool in POOLINGS}
    for pool, lang in product(POOLINGS, TARGETS):
        block_id = f"{pool}/{lang}"
        logits = np.ones((4, 360, 25), dtype="<f8")
        logits[:, ::4] = -1.
        valid = np.ones((4, 25), dtype=bool)
        changed_valid = valid.copy()
        if unestimable and block_id == "last_caption/en":
            valid[list(reversed(LANGUAGES)).index("bn"), 0] = False
            changed_valid[LANGUAGES.index("bn"), 0] = False
        anchor = put("stage4_prediction_block", {
            "schema": "stage4.prediction.v1", "plan": stage4, "plan_identity": "stage4-test",
            "block_id": block_id, "block": blocks[block_id],
            "provenance": {"sources": [ordinary[r["source_group"]] for r in routes]},
            "rows": [{"image_id": i, "language": lang, "caption_id": i + lang, "split": "SCREEN"} for i in reversed(ids)],
        }, {"logits.npy": npy(logits[:, ::-1]), "estimable.npy": npy(valid)})
        changed_ids = sorted(changed[lang, 1] | changed[lang, 2])
        indices = {iid: i for i, iid in enumerate(changed_ids)}
        maps = {}
        for draw in DRAWS:
            row_map = {}
            for i, iid in enumerate(ids):
                if iid in changed[lang, draw]:
                    original_draw = min(k for k in DRAWS if iid in changed[lang, k])
                    row_map[str(i)] = {"changed_view_index": indices[iid], "image_id": iid,
                                       "caption_id": views[iid, lang, original_draw]["selected_caption_id"],
                                       "caption_text_sha256": "alternate"}
            maps[f"draw_{draw}"] = {"changed_row_map": row_map}
        change = put("phase2_prediction_block", {
            "schema": "phase2.prediction.v1", "experiment": "E07", "confirm_excluded": True, "model": "qwen",
            "midpoint_depth": 18, "condition": "image_caption", "pooling": pool, "target_language": lang,
            "split": "SCREEN", "category_order": categories, "screen_ids_sha256": fingerprint(ids),
            "n_screen_images": 360, "n_categories": 25, "plan": phase2, "e07_audit_ref": audit,
            "draw0_block_ref": anchor, "e07_verdict": "passed_restricted",
            "draw0_self_check": {"passed": True, "max_abs_diff": 0.}, "draw_indices": maps,
            "source_languages": list(LANGUAGES), "n_changed_views": len(changed_ids),
            "routes": [{"source_language": s, "row_index": i,
                        "source_system_ref": {"group_id": f"group-{s}", **ordinary[f"group-{s}"]}}
                       for i, s in enumerate(LANGUAGES)],
        }, {"logits.npy": npy(np.zeros((4, len(changed_ids), 25), dtype="<f8")),
            "estimable.npy": npy(changed_valid)}, model_id=model_id)
        inventories[pool][lang] = {"changed": change, "draw0": anchor, "model_fingerprint": model_id}
    body = {"schema": "phase3.e46_plan.v1", "experiment": "E46", "confirm_excluded": True,
            "split": "SCREEN", "condition": "image_caption", "models": DEPTHS,
            "poolings": list(POOLINGS), "primary_pooling": "caption_mean", "decision": DECISION,
            "inputs": {"e07_reports": E07_REPORTS, "stage4_plan": stage4, "dataset": dataset,
                       "e07_audit": audit, "phase2_plan": phase2},
            "categories": categories, "panel": categories[:7], "screen_ids": ids, "cohorts": cohorts,
            "bootstrap": {"shape": [2000, 360], "sha256": sha256(draws.tobytes()).hexdigest(),
                          "file_sha256": sha256(draws_file).hexdigest()},
            "blocks": {"qwen": inventories, "gemma": {}}}
    return put("phase3_e46_plan", dict(body, identity=fingerprint(body))), inventories


class E46Tests(unittest.TestCase):
    def test_rates_match_expanded_images_and_threshold_ties(self):
        logits = np.array([[0., -1., 1., -1.], [-1., 0., -1., 1.], [1., 1., 1., 1.], [-1., -1., -1., -1.]])
        y = np.array([1, 1, 0, 0], dtype=bool)
        draws = np.array([[0, 0, 1, 2], [2, 2, 3, 3], [1, 0, 3, 2]])
        result, _ = measure(logits, y, np.vstack((np.ones(4), bootstrap_counts(draws))))
        decisions = logits >= 0.
        for k, rows in enumerate(np.vstack((np.arange(4), draws))):
            for edge, (a, b) in EDGES.items():
                self.assertAlmostEqual(result[f"disagreement_{edge}"][k],
                                       (decisions[rows, a] != decisions[rows, b]).mean())
        self.assertIsNotNone(result["gap"][0])
        self.assertTrue(np.isnan(result["correct_to_wrong_positive"][2]))
        self.assertTrue(np.isfinite(result["gap"][2]))

    def test_fixture_publish_resume_and_corruption(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            plan, inventory = fixture(root)
            result = run(root, plan, "qwen", "e" * 64, "local-development")
            folder = (root / result["path"]).parent
            data = json.loads((folder / "body.json").read_text(encoding="utf-8"))
            self.assertEqual(len(data["strata"]), 168)
            self.assertTrue(data["checks"]["passed"])
            row = next(s for s in data["strata"] if s["category"] == "plant.n.02"
                       and s["target_pair"] == ["en", "hi"] and s["draw"] == 1)
            self.assertEqual(row["known"], row["images"] - 1)
            overall = data["summaries"]["overall"]
            self.assertEqual(overall["caption_mean"]["gap"]["interval"]["valid_draws"], 2000)
            self.assertEqual(overall["mean_minus_last"]["gap"]["value"], 0.)
            self.assertEqual(run(root, plan, "qwen", "e" * 64, "local-development", result), result)
            with self.assertRaises(ContractError):
                run(root, plan, "qwen", "f" * 64, "local-development", result)
            with self.assertRaises((ContractError, KeyError)):
                run(root, plan, "gemma", "e" * 64, "local-development", result)
            block = (root / inventory["last_caption"]["en"]["changed"]["path"]).parent
            (block / "logits.npy").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "qwen/last_caption/en.*checksum"):
                run(root, plan, "qwen", "e" * 64, "local-development")

    def test_required_unestimable_cell_blocks_result(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            plan, _ = fixture(root, unestimable=True)
            with self.assertRaisesRegex(ContractError, "Unestimable required E46 cell"):
                run(root, plan, "qwen", "e" * 64, "local-development")
            self.assertFalse((root / "phase3").exists())


if __name__ == "__main__":
    unittest.main()

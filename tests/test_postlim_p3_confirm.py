from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.common.contracts import ContractError, LANGUAGES, require_extraction_split
from src.common.data import json_bytes
from src.postlim import p3_confirm as p3
from src.stage3.artifacts import Store, array_bytes


class ConfirmationPipelineTest(unittest.TestCase):
    def test_paired_bounds_exclude_point(self):
        values = np.r_[1., np.full(p3.MIN_VALID, .01), np.full(4, np.nan)]
        self.assertFalse(p3.bound(values)["passed"])
        self.assertEqual(p3.bound(values)["valid_draws"], p3.MIN_VALID)
        values[1:] = .02
        self.assertTrue(p3.bound(values)["passed"])
        values[2:] = np.nan
        self.assertIsNone(p3.bound(values)["lower_adjusted"])

    def test_fixture_cohort_analysis_synthesis(self):
        with TemporaryDirectory() as directory, ExitStack() as mocks:
            for name, value in (("DRAWS", 32), ("MIN_VALID", 30)):
                mocks.enter_context(patch.object(p3, name, value))
            mocks.enter_context(patch.object(p3, "runtime", return_value={"fixture": True, "split_seed": "fixture"}))
            store = Store(Path(directory), {"fixture": True, "split_seed": "fixture"})
            store.dataset = "c" * 64
            ids = [f"{i+1:016x}" for i in range(8)]
            categories = [f"root{i}" for i in range(25)]
            targets = [{"image_id": i, "split": "CONFIRM", "values": [int(j >= 4)] * 25}
                       for j, i in enumerate(ids)]
            targets[0]["values"][0] = None
            records = [{"image_id": i, "language": l, "split": "CONFIRM", "caption_id": f"{i}:{l}"}
                       for i in ids for l in LANGUAGES]
            dataset = p3.save(store, "stage1_dataset", {}, [], {
                "targets.jsonl": b"".join(json_bytes(row) for row in targets),
                "records.jsonl": b"".join(json_bytes(row) for row in records),
                "splits.json": json_bytes({"CONFIRM": ids}),
            })
            mass = np.ones((p3.DRAWS, len(ids)), dtype="<i2")
            ready = {m: dataset for m in p3.MODELS}
            plan = dict(dataset=dataset, ids=ids, ready=ready, categories=categories, primary=categories[:1],
                        design={"minimum_support": 2, "token_draws": 16},
                        bootstrap_hash=sha256(mass.tobytes()).hexdigest())
            lock = p3.save(store, "p3_lock", plan, [dataset], {"bootstrap.npy": array_bytes(mass)})
            scores = {}
            for model in p3.MODELS:
                rows, single = [], []
                anchors = np.zeros((len(records), 2, 8, 25), dtype="<f8")
                for n, row in enumerate(records):
                    slots, pairs = p3.tokenize_draws(row["image_id"], 4)
                    rows.append(dict(row, unique_positions=slots, pair_slots=pairs, eligible=True, caption_tokens=4))
                    # Last-trained gain 0.5. Mean-trained gain 1.0 on transfer and diagonals.
                    sign = 1 if n // len(LANGUAGES) >= 4 else -1
                    anchors[n, 1] = sign
                    anchors[n, 0, 4:] = -sign
                    single.append(np.stack([np.full((8,25), sign*(1 if j % 2 == 0 else -.5))
                                            for j in range(len(slots))]))
                chunk = p3.save(store, "p3_chunk", {"model": model, "rows": rows}, [lock, dataset],
                                {"anchors.npy": array_bytes(anchors),
                                 "singletons.npy": array_bytes(np.concatenate(single).astype("<f8"))})
                scores[model] = p3.save(store, "p3_scores", {
                    "lock": lock, "model": model, "chunks": [chunk], "eligible": [True]*len(rows),
                    "valid": np.ones((8,25), dtype=bool).tolist(),
                }, [lock, chunk])
            cohort = p3.cohort(store, lock, plan, scores)
            self.assertEqual(store.json(cohort, "body.json", "p3_cohort")["indices"], list(range(8)))
            reports = {m:p3.analyze(store,lock,plan,scores[m],cohort) for m in p3.MODELS}
            result = p3.synthesize(store,lock,reports,{})
            body = store.json(result,"body.json","p3_synthesis")
            self.assertEqual(body["decisions"], {"H1":"confirmed", "H2":"did_not_meet_threshold", "H3":"confirmed"})
            for report in reports.values():
                primary = store.json(report,"body.json","p3_analysis")["primary"]
                self.assertEqual([primary[k]["estimate"] for k in ("H1","H2_transfer","H2_gap","H3")],
                                 [.5,.5,0.,1.])
            self.assertIn(b"failed in all three", store.payload(result,"decision_register.md","p3_synthesis"))
            bad = dict(scores)
            bad[p3.MODELS[0]] = scores[p3.MODELS[1]]
            with self.assertRaises(ContractError):
                p3.cohort(store,lock,plan,bad)

    def test_wrong_lock_stops_before_loading_inputs(self):
        with self.assertRaises(ContractError):
            p3.extract(None, {"sha256":"a"}, {}, "qwen", "b")
        from types import SimpleNamespace
        with self.assertRaises(ContractError):
            require_extraction_split(SimpleNamespace(split="CONFIRM"),"preliminary_features")


if __name__ == "__main__":
    unittest.main()


"""Check D4 panel, request scope, paired bootstrap and multiplicity."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase
from hashlib import sha256

import numpy as np

from src.common.contracts import ContractError
from src.phase5.d4_prepare import external
from src.phase5.d4_score import paired_auc, summarize
from src.phase5.d4_shared import bootstrap, execution, jobs, lanes, panel


class D4Test(TestCase):
    def test_balanced_requests_and_bootstrap(self):
        ids=[f"{i:016x}" for i in range(64)]
        cats=["person.n.01"]
        y={iid:{cats[0]:i%2} for i,iid in enumerate(ids)}
        cohort=panel(ids,y,cats,"fixture")
        self.assertEqual(len(cohort[cats[0]]),48)
        self.assertEqual(sum(y[i][cats[0]] for i in cohort[cats[0]]),24)
        body=dict(categories=cats,panels=cohort,companion_panel=cohort,mode="confirm")
        rows={(iid,lang):SimpleNamespace(split="CONFIRM",image_id=iid,language=lang,caption_id="fixture")
              for iid in ids for lang in ("en","hi","bn","te")}
        target=jobs(body,rows,y,"qwen","contradictory")
        self.assertEqual(len(target),192)
        self.assertTrue(all(job.cue is not bool(y[job.row.image_id][cats[0]]) for job in target))
        self.assertNotIn("rescue",lanes(body,"gemma"))
        draws=bootstrap(len(ids))
        self.assertEqual(draws.shape,(2000,64))
        np.testing.assert_array_equal(draws.sum(1),64)

    def test_bootstrap_and_confirmatory_bounds(self):
        y=np.asarray([0,1]*20)
        z=2*y-1
        counts=np.ones((2001,len(y)),dtype=np.int64)
        np.testing.assert_array_equal(paired_auc(y,z,-z,counts),1.)
        body={"mode":"confirm"}
        body["design"]=execution(body)
        values={l:{k:np.full(2001,.9) for k in ("truth_auc_c","cue_conf_auc","auroc_drop","flip_asymmetry")}
                for l in ("en","hi","bn","te")}
        reports,indic=summarize(body,"qwen",values)
        self.assertTrue(reports["bn"]["auroc_drop"]["passed"])
        self.assertEqual(indic["truth_auc_c"]["estimate"],0.)

    def test_external_hash_overlap_is_rejected(self):
        raw=b"duplicate"
        digest=sha256(raw).hexdigest()
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"image.jpg").write_bytes(raw)
            store=SimpleNamespace(root=root,protocol={"category_order":["person.n.01"]},
                rows=lambda *args:[dict(image_id="0000000000000000",image_sha256=digest)])
            entry=dict(image_id="0000000000000001",image_path="image.jpg",image_sha256=digest,
                       captions={lang:"text" for lang in ("en","hi","bn","te")},parallel_verified=True,caption_source="fixture")
            with self.assertRaises(ContractError):
                external(store,dict(common=dict(categories=["person.n.01"])),dict(dataset={}),
                         dict(schema="external_parallel_v1",benchmark="fixture",label_mapping="fixture",images=[entry]))

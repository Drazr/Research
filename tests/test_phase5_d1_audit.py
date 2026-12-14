"""D1 parser and strict-score parity fixtures."""
import unittest

from src.common.contracts import ContractError
from src.phase5.d1_audit import parse_joint_relaxed, verify_joint_summary


class AuditTests(unittest.TestCase):
    def test_lists_conserve_frozen_ids_and_record_format(self):
        cats=["food.n.01","tableware.n.01"]
        for text,label in (
            ('["food.n.01", "tableware.n.01"]',"valid_strict"),
            ("[food.n.01, tableware.n.01]","unquoted_valid"),
            ("[food.n.01 tableware.n.01]","unquoted_valid"),
            ('["food.n.01","food.n.01","tableware.n.01"]',"duplicate_valid"),
            ("\x60\x60\x60json\n[food.n.01, tableware.n.01]\n\x60\x60\x60","markdown_fenced"),
            ('Detected: ["food.n.01","tableware.n.01"].',"extra_text"),
            ('["tableware.n.01","food.n.01"]',"reordered_valid"),
        ):
            with self.subTest(text=text):
                values,diag=parse_joint_relaxed(text,cats)
                self.assertEqual(values,cats)
                self.assertEqual(diag["label"],label)
        values,diag=parse_joint_relaxed("[food.n.01, unknown.n.01]",cats)
        self.assertIsNone(values)
        self.assertEqual(diag["unknown_token_count"],1)
        self.assertEqual(parse_joint_relaxed('["food.n.01","food.n.01"]',cats)[1]["duplicate_count"],1)
        self.assertIsNone(parse_joint_relaxed("",cats)[0])
        self.assertIsNone(parse_joint_relaxed("[food.n.01] [tableware.n.01]",cats)[0])
        self.assertEqual(parse_joint_relaxed("[]",cats)[0],[])

    def test_parity_failures_do_not_pass(self):
        row={"auroc":{"estimate":.9,"lower":.8,"upper":.98,"valid_draws":2000}}
        verify_joint_summary(row,row)
        with self.assertRaisesRegex(ContractError,"estimate"):
            verify_joint_summary(row,{"auroc":dict(row["auroc"],estimate=.899)})

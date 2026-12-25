import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import base_error_correction
from base_error_correction.base_polisher import Calibration, polish_bases
from visualizer.base_view import BaseChunkStore, base_overview, change_list

MODELS = Path(base_error_correction.__file__ or base_error_correction.__path__[0]).parent / "models"
#        1234567890123456789012345678901234567890
DRAFT = "ACGTTGCAAGCTTAGGCATCCGATTACGGATCAGTCCATG"


def run(rows, **settings):
    """rows: (position, slot, predicted, confidence)"""
    cal = Calibration.load(MODELS / "base_calibration.json")
    cal = Calibration(**{**cal.__dict__, **settings})
    table = pd.DataFrame(rows, columns=["position", "slot", "predicted_label", "confidence"])
    table.insert(0, "contig", "c")
    table["draft_symbol"] = [("-" if s else DRAFT[p - 1]) for p, s in zip(table.position, table.slot)]
    table["error_proba"], table["feature"] = table["confidence"], np.nan
    return polish_bases(table, SimpleNamespace(names=["c"], seqs=[DRAFT]), cal)


def store_for(result):
    return BaseChunkStore([{"name": "c", "sequence": result.corrected["c"]}],
                          {"c": {"sequence": DRAFT}}, result, ["feature"], 256)


class BaseModelTests(unittest.TestCase):
    def test_change_and_error_types(self):
        t = run([(1, 0, "A", .9), (2, 0, "T", .999), (3, 0, "-", .999), (5, 1, "G", .999), (7, 1, "-", .9)]).table
        self.assertEqual(t.change_type.tolist(), ["", "sub", "del", "ins", ""])
        self.assertEqual(t.error_type.tolist(), ["correct", "mismatch", "insertion", "deletion", "correct"])

    def test_calibration_matches_fitted_curve(self):
        t = run([(2, 0, "T", .2), (4, 0, "-", .6), (9, 1, "G", .9999999), (12, 0, "T", .8)]).table
        np.testing.assert_allclose(t.p_correct[:3], [0.0, 0.9, 1.0], atol=1e-6)
        self.assertTrue(np.isnan(t.p_correct[3]))

    def test_events_and_actions(self):
        rows = [(2, 0, "T", .27), (3, 0, "A", .9999), (5, 0, "-", .99), (6, 0, "-", .99)]
        rows += [(p, 0, "-", .99) for p in range(20, 26)]          # six bases: too long for auto
        t = run(rows).table
        self.assertEqual(t.event.tolist()[2:], [0, 0] + [1] * 6)
        self.assertEqual(t.action.tolist(), ["keep", "auto"] + ["auto (verify)"] * 2 + ["review"] * 6)
        self.assertEqual(set(run(rows, review_budget=0).table.action[4:]), {"keep"})

    def test_apply_and_exact_edits(self):
        result = run([(2, 0, "T", 1), (3, 0, "-", 1), (3, 1, "A", 1), (3, 2, "-", 1), (3, 3, "C", 1), (40, 1, "T", 1)])
        self.assertEqual(result.corrected["c"], "AT" + "AC" + DRAFT[3:] + "T")
        pos, kind, _ = result.edits["c"]
        self.assertEqual((pos.tolist(), kind.tolist()), ([1, 2, 3, 3, 40], [0, 2, 1, 1, 1]))

    def test_dashboard_window_matches_decisions(self):
        result = run([(2, 0, "T", 1), (5, 0, "T", .9), (8, 0, "C", .4), (10, 1, "T", 1), (12, 0, "-", .6)])
        store = store_for(result)
        window = json.loads(store.json_bytes(0, 0))
        self.assertEqual(window["raw"].replace("-", ""), DRAFT)
        self.assertEqual(window["corrected"].replace("-", ""), result.corrected["c"])
        status = {p: s for p, s in zip(window["pos"], window["status"]) if p}
        self.assertEqual([status[p] for p in (1, 2, 5, 8, 12)], ["n", "g", "c", "r", "v"])
        self.assertEqual(window["status"][window["pos"].index(None)], "g")
        o = base_overview(store)[0]
        self.assertEqual((o["sub"], o["ins"], o["dele"]), (1, 1, 1))
        self.assertEqual([t["marks"] for t in o["tracks"]], [[2, 10, 12], [12], [8], [5]])

    def test_every_prediction_at_a_position_is_reported(self):
        store = store_for(run([(10, 0, DRAFT[9], .9), (10, 1, "T", 1), (10, 2, "-", .9)]))
        site = store.site(store.contigs[0], 10)
        self.assertEqual((site["decision"], site["inserted"], len(site["calls"])), ("deletion", "T", 3))
        self.assertEqual(store.find_row("c", 10, 2), 2)

    def test_change_list_alignment(self):
        entries = change_list(store_for(run([(10, 1, "T", 1), (20, 0, "-", 1), (21, 0, "-", 1)])))
        by = {e["position"]: e for e in entries}
        self.assertEqual((by[10]["draft"], by[10]["new"]), (DRAFT[2:10] + "-" + DRAFT[10:18], DRAFT[2:10] + "T" + DRAFT[10:18]))
        self.assertEqual(by[20]["new"], DRAFT[11:19] + "--" + DRAFT[21:29])


if __name__ == "__main__":
    unittest.main()

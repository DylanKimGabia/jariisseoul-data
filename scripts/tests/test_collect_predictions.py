"""예측 기록의 누설/중복/기간/구간 구분 검증. 실제 API 호출 없음."""
import importlib.util
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from jariml import Predictor
from jariml.engines import INTERFACE_VERSION

spec = importlib.util.spec_from_file_location("collect_predictions", ROOT / "scripts" / "collect_predictions.py")
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


class FakeEngine:
    history_steps = 13

    def predict(self, occ, cap, origins, horizons):
        return pd.DataFrame([
            {"t": origins[0], "PKLT_CD": code, "h": h, "pred": occ.iloc[-1][code]}
            for h in horizons for code in occ.columns
        ])


class TestArchive(unittest.TestCase):
    def test_dates(self):
        self.assertTrue(archive.in_window(datetime(2026, 12, 21)))
        self.assertTrue(archive.in_window(datetime(2026, 12, 27, 23)))
        self.assertFalse(archive.in_window(datetime(2026, 12, 20, 23)))
        self.assertFalse(archive.in_window(datetime(2026, 12, 28)))
        self.assertFalse(archive.in_window(datetime(2026, 12, 21, 0, 10)))

    def test_forecast_without_future(self):
        base = datetime(2026, 12, 21)
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "live").mkdir()
            rows = []
            for i in range(-60, 11, 10):
                t = base + timedelta(minutes=i, seconds=20)
                for lot in ("001", "002"):
                    rows.append({
                        "collected_at": t, "PKLT_CD": lot, "NOW_PRK_VHCL_CNT": 90 if i > 0 else 20,
                        "TPKCT": 100, "PRK_STTS_YN": 1, "NOW_PRK_VHCL_UPDT_TM": t
                    })
            rows = pd.DataFrame(rows)
            for day, g in rows.groupby(rows.collected_at.dt.date):
                g.to_csv(data / "live" / f"{day}.csv", index=False)
            recent = archive.read_recent(base, base + timedelta(minutes=12), data)
            self.assertEqual(recent.collected_at.max(), pd.Timestamp(base) + pd.Timedelta(seconds=20))
            self.assertTrue((recent.cnt == 20).all())
            self.assertEqual(set(recent.PKLT_CD), {"001", "002"})

            lot_master = pd.DataFrame({"TPKCT": [100, 100], "PKLT_NM": ["A", "B"]}, index=["001", "002"])
            edges = {"horizon_bins": [6, 12, 24], "occ_bins": [.5, .8, .9, 1.01]}
            artifacts = {
                "interface_version": INTERFACE_VERSION,
                "engine": FakeEngine(),
                "config": {"preprocess": {"holidays": []}, "target": {"free_threshold": 3, "max_horizon_steps": 24}},
                "lots": ["001", "002"],
                "lot_master": lot_master,
                "profile": {"values": np.full((2, 288, 2), .5), "lots": ["001", "002"]},
                "residuals": {"edges": edges, "table": {(i, j): np.array([0.0]) for i in range(3) for j in range(4)}}
            }
            pred = archive.forecast(Predictor(artifacts), recent, base)
            self.assertEqual(len(pred), 72)
            self.assertEqual(pred.arrival.min(), pd.Timestamp(base) + pd.Timedelta(minutes=5))
            self.assertEqual(pred.arrival.max(), pd.Timestamp(base) + pd.Timedelta(hours=3))
            self.assertTrue((pred.loc[pred.horizon_min <= 120, "pred_free"] == 80).all())
            self.assertTrue((pred.loc[pred.horizon_min > 120, "pred_free"] == 50).all())
            self.assertTrue(pred.loc[pred.horizon_min > 120, "prob_free_ge_k"].isna().all())
            self.assertTrue(pred.loc[pred.horizon_min <= 120, "prob_free_ge_k"].notna().all())
            self.assertTrue(pred.observed_this_hour.all())
            self.assertFalse(pred.duplicated(["PKLT_CD", "horizon_min"]).any())

    def test_write_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions" / "0000.csv"
            self.assertTrue(archive.write_once(pd.DataFrame({"x": [1]}), path))
            self.assertFalse(archive.write_once(pd.DataFrame({"x": [2]}), path))
            self.assertEqual(pd.read_csv(path).x.tolist(), [1])
            self.assertEqual(list(path.parent.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()

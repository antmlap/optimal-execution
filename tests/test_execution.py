"""Black-box model tests. The reference solution does not call C++ internals."""

from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from scripts.replay import replay, shortfall
from scripts.stress import study as stress

BINARY = Path("build/execution").resolve()


class Study(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def study(self, *args, paths=2000, threads=1):
        cmd = [str(BINARY), "--out", str(self.root), "--paths", str(paths),
               "--threads", str(threads), *map(str, args)]
        subprocess.run(cmd, capture_output=True, check=True)
        self.x = self.load("inventory")
        self.cfg = self.load("inputs")
        self.cost = self.load("costs")

    def load(self, name):
        return np.genfromtxt(self.root / (name + ".csv"), delimiter=",", names=True,
                             dtype=None, encoding="utf-8")

    def test_three_solvers(self):
        # Solve the full first-order system in inventory coordinates.
        for n, lam in [(2, 1e-8), (39, 3e-7), (78, 1e-5), (51, 0)]:
            self.study("--steps", n, "--lambda", lam)
            c = self.cfg
            a = c["eta"] * n - c["gamma"] / 2
            b = lam * c["sigma"]**2 / n
            off = np.diag(np.full(n - 2, -a), k=1)
            matrix = np.eye(n - 1) * (2 * a + b) + off + off.T
            rhs = np.zeros(n - 1)
            rhs[0] = a * c["shares"]
            reference = np.linalg.solve(matrix, rhs)
            np.testing.assert_allclose(self.x["ac"][1:-1], reference, atol=1e-7, rtol=1e-10)
            np.testing.assert_allclose(self.x["ac"], self.x["bellman"], atol=1e-7, rtol=1e-10)

    def test_inventory_and_objective(self):
        self.study()
        for name in ["ac", "twap", "vwap", "bellman"]:
            x = self.x[name]
            self.assertEqual(x[0], self.cfg["shares"])
            self.assertEqual(x[-1], 0)
            self.assertTrue(np.all(np.diff(x) <= 0))
        self.assertEqual(self.cost["objective_bp"].argmin(), 0)
        self.assertEqual(self.cost["expected_bp"].argmin(), 1)
        self.assertEqual(self.cost["sd_bp"].argmin(), 0)

    def test_fractional_initial_inventory(self):
        # Multiplying 1000.01 by three and dividing back loses one ulp.
        self.study("--steps", 3, "--shares", 1000.01, "--lambda", 0)
        self.assertEqual(self.x["twap"][0], 1000.01)
        np.testing.assert_allclose(-np.diff(self.x["twap"]), 1000.01 / 3)
        np.testing.assert_array_equal(self.x["ac"], self.x["twap"])

    def test_frontier(self):
        self.study()
        f = self.load("frontier")
        self.assertTrue(np.all(np.diff(f["sd_bp"]) <= 1e-9))
        self.assertTrue(np.all(np.diff(f["expected_bp"]) >= -1e-9))

    def test_zero_risk(self):
        for arg in ["--lambda", "--sigma"]:
            self.study(arg, 0)
            np.testing.assert_array_equal(self.x["ac"], self.x["twap"])
        np.testing.assert_allclose(self.cost["mc_mean_bp"], self.cost["expected_bp"])
        np.testing.assert_equal(self.cost["mc_sd_bp"], 0)

    def test_large_lambda(self):
        self.study("--lambda", 1e14)
        self.assertTrue(np.isfinite(self.x["ac"]).all())
        self.assertLess(self.x["ac"][1], .001)

    def test_single_trade(self):
        self.study("--steps", 1)
        # No inventory after the trade and no prior permanent impact.
        np.testing.assert_allclose(self.cost["expected_bp"], 8.5)
        np.testing.assert_array_equal(self.cost["mc_sd_bp"], 0)

    def test_direct_cashflows_and_moments(self):
        self.study("--steps", 13, "--shares", 123456, "--spread", .007)
        c = self.cfg
        for i, strategy in enumerate(["ac", "twap", "vwap"]):
            x = self.x[strategy]
            q = -np.diff(x)
            expected = shortfall(np.full(13, c["spot"]), q, c["gamma"], c["eta"], c["spread"])
            sd = np.linalg.norm(x[1:]) * c["sigma"] / np.sqrt(13) * 1e4 / (c["shares"] * c["spot"])
            self.assertAlmostEqual(self.cost["expected_bp"][i], expected)
            self.assertAlmostEqual(self.cost["sd_bp"][i], sd)

    def test_monte_carlo(self):
        self.study(paths=60000)
        for row in self.cost:
            mu, sd = row["expected_bp"], row["sd_bp"]
            self.assertLess(abs(row["mc_mean_bp"] - mu), 6 * sd / np.sqrt(60000))
            self.assertLess(abs(row["mc_sd_bp"] - sd), .025 * sd)
            self.assertLess(abs(row["p95_bp"] - mu - 1.644854 * sd), .05 * sd)
            self.assertLess(abs(row["es95_bp"] - mu - 2.062713 * sd), .05 * sd)
            delta = mu - self.cost["expected_bp"][1]
            self.assertLessEqual(abs(row["delta_twap_bp"] - delta), 6 * row["paired_se_bp"])

    def test_worker_reproducibility(self):
        self.study(paths=5001, threads=1)
        a = (self.root / "costs.csv").read_bytes()
        self.study(paths=5001, threads=4)
        self.assertEqual(a, (self.root / "costs.csv").read_bytes())
        self.study("--seed", 123, paths=5001, threads=4)
        self.assertNotEqual(a, (self.root / "costs.csv").read_bytes())

    def test_reject_bad_parameters(self):
        for arg, value in [("--eta", "1e-12"), ("--lambda", "-1"), ("--spot", "nan"),
                           ("--steps", "0"), ("--threads", "0"), ("--seed", "oops"),
                           ("--paths", "1"), ("--bogus", "10")]:
            self.assertEqual(subprocess.run([BINARY, arg, value], capture_output=True).returncode, 1)

    def test_replay_no_lookahead(self):
        self.study("--steps", 2)
        file = self.root / "test.csv"
        raw = ("date,step,mid,volume\n2025-01-02,0,100,20\n2025-01-02,1,99,80\n"
               "2025-01-03,0,100,10\n2025-01-03,1,101,90\n")
        file.write_text(raw)
        row = replay(self.root, file, 1)[0]
        file.write_text(raw.replace("101,90", "101,1"))
        self.assertEqual(row, replay(self.root, file, 1)[0])
        self.assertEqual(row[0], "2025-01-03")
        self.assertAlmostEqual(row[2], self.cost["expected_bp"][1] - 50)
        self.assertLess(row[3], row[2])

    def test_reject_incomplete_history(self):
        self.study("--steps", 2)
        file = self.root / "broken.csv"
        file.write_text("date,step,mid,volume\n2025-01-02,0,100,20\n2025-01-03,0,99,80\n")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            replay(self.root, file, 1)

    def test_reject_corrupt_replay_inventory(self):
        self.study("--steps", 2)
        prices = self.root / "prices.csv"
        prices.write_text("date,step,mid,volume\n2025-01-02,0,100,20\n2025-01-02,1,99,80\n"
                          "2025-01-03,0,100,10\n2025-01-03,1,101,90\n")
        for field, values in [("twap", [1e6, 2e6, 0]), ("twap", [1e6, np.nan, 0]),
                              ("ac", [1e6 + 1, 5e5, 1]), ("step", [0, 2, 1])]:
            with self.subTest(field=field, values=values):
                np.savetxt(self.root / "inventory.csv",
                           np.column_stack([values if key == field else self.x[key]
                                            for key in ("step", "ac", "twap")]),
                           delimiter=",", header="step,ac,twap", comments="")
                with self.assertRaisesRegex(ValueError, "schedule does not match model"):
                    replay(self.root, prices, 1)

    def test_misspecification(self):
        self.study()
        rows = {(a, b): (ac, twap, gap) for a, b, ac, twap, gap in stress(self.root)}
        ac, twap, gap = rows[1., 1.]
        self.assertAlmostEqual(ac, self.cost["objective_bp"][0])
        self.assertAlmostEqual(twap, self.cost["objective_bp"][1])
        self.assertLess(gap, 0)
        self.assertGreater(rows[4., .5][2], 0)

"""Small CPU checks for the frozen W2 replay contract, without private files."""
from contextlib import redirect_stderr
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import live_policy
from simulator import simulation
from simulator.matrix import SEEDS
import w2_cache_audit as audit
import w2_input as inputs


class W2InputTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for module in (simulation, live_policy):
            self.addCleanup(setattr, module, "uniform", module.uniform)

    def package(self):
        # First two rows share a two-block edge, but only the first and
        # third share the following block. The last row has no complete block.
        data = dict(at=[0., 120000.125, 120000.125, 899999.75],
                    lengths=np.array([800, 785, 800, 5], dtype=np.int32),
                    indexes=[0, 2, 4, 6, 6],
                    paths=[[2, 2], [4, 3], [2, 2], [3, 3], [2, 2], [4, 3]],
                    draws=np.zeros((len(SEEDS), 4, 3)))
        data["draws"][SEEDS.index(inputs.SEED)] = [[.8, .3, .7], [.9, .1, .2],
                                                   [.1, .2, .3], [.4, .6, .2]]
        path = self.root / "w2.npz"
        np.savez(path, **{f"s{inputs.SAMPLE}_w0_{k}": v for k, v in data.items()})
        spec = dict(sample_seed=inputs.SAMPLE, sample_denominator=41, window_ms=900000,
                    warmup_ms=120000, windows=1)
        info = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    prefix_sha256=inputs.MASK_SHA256, stages=inputs.STAGES,
                    profiles=[{}] * inputs.SAMPLE + [dict(spec=spec)])
        header = json.dumps(info, sort_keys=True, separators=(",", ":"))
        (self.root / "w2.json").write_text(header)
        digest = hashlib.sha256(header.encode()).hexdigest()
        ctx = patch.multiple(inputs, PACKAGE_SHA256=digest, COHORT=(4, 3, 2390, 1590, 4))
        ctx.start()
        self.addCleanup(ctx.stop)
        return path

    def test_frozen_order_draws_and_partial_blocks(self):
        self.package()
        a, b, c, d = inputs.load_window(self.root)
        self.assertEqual((b.arrival_ms, c.arrival_ms, d.arrival_ms),
                         (120000.125, 120000.125, 899999.75))
        self.assertEqual([r.output_tokens for r in (a, b, c, d)], [1] * 4)
        self.assertEqual([len(r.pages) for r in (a, b, c, d)], [50, 49, 50, 0])
        self.assertEqual(simulation.uniform(inputs.SEED, b, "tie"), .9)
        self.assertEqual(live_policy.uniform(inputs.SEED, b, "service"), .1)
        self.assertEqual(simulation.uniform(inputs.SEED, c, "bucket"), .3)
        with self.assertRaises(ValueError):
            simulation.uniform(inputs.SEED + 1, b, "service")
        self.assertEqual(a.pages[:32], b.pages[:32])
        self.assertNotEqual(a.pages[32], b.pages[32])
        self.assertEqual(a.pages[:48], c.pages[:48])
        self.assertNotEqual(a.pages[48], c.pages[48])

        bank = inputs.TokenBank(self.root)
        x, y, z, tail = [bank.prompt(r.request_id, 0) for r in (a, b, c, d)]
        self.assertEqual(list(map(len, (x, y, z, tail))), [800, 785, 800, 5])
        self.assertEqual(x[:512], y[:512])
        self.assertNotEqual(x[512:528], y[512:528])
        self.assertEqual(x[:768], z[:768])
        self.assertNotEqual(x[768:784], z[768:784])
        self.assertEqual(bank.prompt("0-0", 35), [132070, *x[1:]])
        self.assertEqual(x[0], 132000)
        for key, epoch in (("0-4", 0), ("1-0", 1), ("0-1", -1)):
            with self.assertRaises(ValueError):
                bank.prompt(key, epoch)

    def test_wrong_package_and_disconnected_edge(self):
        path = self.package()
        path.write_bytes(path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "Unexpected W2 data"):
            inputs.load_window(self.root)
        with self.assertRaisesRegex(ValueError, "radix edge"):
            inputs._pages(np.array([512, 512]), np.array([0, 2, 4]),
                          np.array([[1, 1], [2, 2], [3, 1], [2, 2]]))

    def test_check_six_services_real_hit_granularity_and_trial_identity(self):
        self.package()
        requests = inputs.load_window(self.root)
        paths = {r.request_id: r.pages.tobytes() for r in requests}
        cohort = {r.request_id: (r.arrival_ms, r.input_tokens) for r in requests}
        path = self.root / "w0.json"
        resets = {f"{s}-{e}": dict(kind="reset", epoch=12, window=0,
                                    run=f"{self.root.name}/w0", **dict.fromkeys(audit.ZERO_ON_RESET, 0))
                  for s in range(6) for e in range(2)}
        jobs = [dict(request_id=r.request_id, planned_ms=r.arrival_ms, input_tokens=r.input_tokens,
                     output_tokens=1, generated=1, admitted=r.arrival_ms+i, service=5, engine=1,
                     reused=n, external=0) for i, (r, n) in enumerate(zip(requests, (0, 512, 752, 0)))]
        doc = dict(workload="w2", window=0, epoch=12, package=audit.PACKAGE_SHA256,
                   mask=audit.MASK_SHA256, sample=audit.SAMPLE, seed=audit.SEED, resets=resets, jobs=jobs)
        path.write_text(json.dumps(doc))
        epochs = set()
        row = audit.audit_row(path, paths, cohort, epochs)
        self.assertEqual((row["warning"], row["reset_count"], row["hit_requests"]), ("", 12, 2))
        jobs[2]["reused"] = 784  # the extra 16-token tail page is private
        resets["5-1"]["running"] = 1
        path.write_text(json.dumps(doc))
        with redirect_stderr(StringIO()):
            row = audit.audit_row(path, paths, cohort, epochs)
        self.assertEqual(row["warning"], "repeated_epoch resets unexplained")
        self.assertEqual(row["examples"], "0-2")


if __name__ == "__main__":
    unittest.main()

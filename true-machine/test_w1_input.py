"""Small CPU checks for W1 draws, anonymous prefix pages and cold starts."""
from array import array
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from io import BytesIO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import live_policy
from simulator import simulation
from simulator.frontier_cache import PageRequest
from simulator.policies.engine import tps
from w1_input import TokenBank, W1Request, install_draws, load_window, uniform, _tokens


class W1InputTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "W1 token bank requires numpy")
    def test_mask_then_crop_preserves_indices_and_rebases_timestamp(self):
        import numpy as np
        times = [97,299999,300000,316899,419999,420000,1199653,1199999]
        cols = dict(at=times, lengths=[[16,2]]*8,
                    offsets=range(9), pages=np.arange(1,9,dtype="<u4"),
                    user_slots=[-1]*8, buckets=[[-1,-1]]*8, draws=[[[i/10]*3 for i in range(8)]])
        data = BytesIO()
        np.savez(data, **{"w0_"+k:np.asarray(v) for k,v in cols.items()})
        info = dict(requests=8,scored_requests=7,input_tokens=128,output_tokens=16)
        def package(path):
            return np.load(BytesIO(data.getvalue())), [info]
        with patch("w1_input._package",side_effect=package), \
             patch("w1_input.package_info",return_value=(None,"test")), \
             patch("w1_input.sample_mask",return_value=np.arange(8) != 3), \
             patch("w1_input.COHORT",(5,3,80,48,10)), patch("w1_input.install_draws"):
            rows = load_window(None,0)
            source = load_window(None,0,full=True)
            bank = TokenBank(None)
        self.assertEqual([r.arrival_ms for r in source],times)
        self.assertEqual([r.request_id for r in rows],["0-2","0-4","0-5","0-6","0-7"])
        self.assertEqual([r.arrival_ms for r in rows],[0,119999,120000,899653,899999])
        self.assertEqual(list(rows[0].pages), [3])
        self.assertEqual(rows[0].draws,(.2,.2,.2))
        self.assertEqual(len(bank.prompt("0-2",0)), 16)
        for rid in ("0-1","0-3"):
            with self.assertRaises(ValueError):
                bank.prompt(rid,0)

    def test_original_draws_reach_both_levels(self):
        plain = PageRequest("0-0", 0, 16, 1, array("I", [1]))
        baseline = simulation.uniform(7, plain, "service")
        req = W1Request(**vars(plain), seed=7, draws=(.125, .25, .75))
        refs = [(m, m.uniform) for m in (simulation, live_policy, tps)]
        if "audit" in sys.modules:
            refs.append((sys.modules["audit"], sys.modules["audit"].uniform))
        try:
            install_draws([req])
            self.assertEqual(live_policy.uniform(7, req, "service"), .25)
            self.assertEqual(simulation.uniform(7, req, "bucket"), .75)
            self.assertEqual(tps.uniform(7, replace(req, arrival_ms=17), "tie"), .125)
            self.assertEqual(simulation.uniform(7, plain, "service"), baseline)
            with self.assertRaises(ValueError):
                uniform(17, req, "tie")
        finally:
            for m, original in refs:
                m.uniform = original

    @unittest.skipUnless(find_spec("numpy"), "W1 token bank requires numpy")
    def test_prefix_identity_and_namespace(self):
        import numpy as np
        bank = TokenBank.__new__(TokenBank)
        pages = np.array([1, 2, 3, 1, 2, 4, 5, 6], dtype=np.uint32)
        offsets = np.array([0, 3, 6, 8])
        lengths = np.array([49, 48, 32])
        bank.buffers = [_tokens(pages, offsets, lengths, window) for window in range(2)]
        a, b, c = [bank.prompt(f"0-{i}", 0) for i in range(3)]
        self.assertEqual(list(map(len, (a, b, c))), lengths.tolist())
        self.assertEqual(a[:32], b[:32])
        self.assertNotEqual(a[32:48], b[32:48])
        self.assertNotEqual(a[:16], c[:16])
        self.assertNotEqual(a[0], bank.prompt("1-0", 0)[0])
        self.assertNotEqual(a[0], bank.prompt("0-0", 1)[0])
        self.assertEqual(a[1:], bank.prompt("0-0", 1)[1:])
        self.assertEqual(a, bank.prompt("0-0", 0))
        with self.assertRaises(ValueError):
            bank.prompt("0-1", 512)


if __name__ == "__main__":
    unittest.main()

"""Synthetic regression cases for W3 prefix sampling. No trace or simulator needed."""
import gzip
import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from . import kv_sample as kv
from . import sample as cli


@dataclass(frozen=True)
class Request:
    request_id: int
    arrival_ms: int
    input_tokens: int
    output_tokens: int
    pages: tuple
    sticky_bucket: object = None


def request(i, ms, tokens=256, output=2, path=None, sticky=None):
    # Encode ancestry in the page ID so children of different roots never collide.
    if path is None:
        path = (i,)
    pages = tuple((path[:1 + j // 16], j) for j in range(tokens // kv.PAGE))
    return Request(i, ms, tokens, output, pages, sticky)


class TestPrefixSampling(unittest.TestCase):
    def test_empty_input_and_warmup_only(self):
        self.assertEqual(kv.families([]), [])
        for rows in ([], [request(0, 119999)]):
            self.assertEqual(kv.stats(rows)['potential_pct'], 0)
            with self.assertRaises(ValueError):
                kv.prepare(rows, [0])

    def test_small_window_still_separates_unrelated_prefixes(self):
        rows = [request(i, 120000 + i, path=(i % 3,)) for i in range(6)]
        self.assertEqual(kv.families(rows), [[0, 3], [1, 4], [2, 5]])
        with redirect_stdout(io.StringIO()):
            data, audit = kv.prepare(rows, [0])
        self.assertEqual(len(data[0]), 2)
        self.assertEqual(data[0][0].pages, data[0][1].pages)
        self.assertEqual(audit['samples'][0]['split_groups'], 0)

    def test_interleaved_families_span_warmup_and_retain_source_order(self):
        rows = [request(i, ms, path=(i % 2,))
                for i, ms in enumerate((0, 119999, 120000, 599999))]
        groups = kv.families(rows, max_group=2)
        self.assertEqual(groups, [[0, 2], [1, 3]])
        chosen, info = kv.sample(rows, groups, seed=7, fraction=0.5)
        indices = [r.request_id for r in chosen]
        self.assertIn(indices, groups)
        self.assertEqual(chosen, [rows[i] for i in indices])
        self.assertEqual(kv.stats(chosen)['potential_tokens'], 240)
        self.assertEqual(info['sample_sha256'],
                         sha256(','.join(map(str, indices)).encode()).hexdigest())
        # At full sampling, both groups must be merged in the original time order.
        all_rows, _ = kv.sample(rows, groups, seed=7, fraction=1)
        self.assertEqual(all_rows, rows)

    def test_split_only_oversized_families_and_preserve_terminal_subgroup(self):
        # Root 1 must split at 512. Root 2 fits even though its children differ.
        # Two members of root 1 end before the next split and remain together.
        paths = [(1, 0), (2, 0), (1, 1), (1,), (1, 0), (2, 1), (1,), (1, 1)]
        rows = [request(i, 120000 + i, 256 * len(path), path=path)
                for i, path in enumerate(paths)]
        rows.extend(request(i, 120000 + i, 255, path=(3,)) for i in (8, 9))
        self.assertEqual(kv.families(rows, max_group=2),
                         [[0, 4], [1, 5], [2, 7], [3, 6], [8], [9]])

    def test_cold_start_previous_pages_only_and_final_token_excluded(self):
        warm = request(0, 119999, 32, 99, path=(0,))
        first = request(1, 120000, 48, 1, path=(0,))
        second = request(2, 120001, 48, 11, path=(0,), sticky=0)
        other = request(3, 180000, 32, 257, path=(1,))
        self.assertEqual(kv.stats([first])['potential_tokens'], 0)
        self.assertEqual(kv.stats([first, second])['potential_tokens'], 32)
        stats = kv.stats([warm, first, second, other])
        # First uses the warmup's two pages. Second has three cached pages but
        # using all three would skip the final prompt token. Other starts cold.
        self.assertEqual(stats['potential_tokens'], 64)
        self.assertEqual(stats['potential_pct'], 50)
        self.assertEqual(stats['minute_counts'], [0, 1, 2, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual((stats['n'], stats['n_d'], stats['sticky_keys']), (3, 2, 1))
        self.assertEqual((stats['scored_input'], stats['d_input_tokens'],
                          stats['d_tokens']), (128, 80, 266))

    def test_discarded_prompt_cannot_warm_the_sample(self):
        rows = [request(0, 119999, 32, path=(1,)),
                request(1, 120000, 48, path=(1,)),
                request(2, 130000, 48, path=(1,))]
        chosen, _ = kv.sample(rows, kv.families(rows, max_group=2),
                              seed=4, fraction=1/3)
        self.assertEqual(len(chosen), 1)
        self.assertGreaterEqual(chosen[0].arrival_ms, 120000)
        self.assertEqual(kv.stats(rows)['potential_tokens'], 64)
        self.assertEqual(kv.stats(chosen)['potential_tokens'], 0)

    def test_infeasible_quota_never_breaks_a_family(self):
        rows = [request(i, 120000 + i, path=(i // 2,)) for i in range(4)]
        with self.assertRaisesRegex(ValueError, 'quotas'):
            kv.sample(rows, kv.families(rows, max_group=2), seed=4, fraction=0.25)

    def test_reproducible_across_calls_with_equal_arrival_times(self):
        rows = [request(i, (i // 4) * 60000, 32 + 16 * (i % 3), i + 1)
                for i in range(40)]
        groups = kv.families(rows, max_group=2)
        chosen, info = kv.sample(rows, groups, seed=5)
        self.assertEqual((chosen, info), kv.sample(rows, groups, seed=5))
        self.assertNotEqual(chosen, kv.sample(rows, groups, seed=6)[0])
        self.assertEqual(len(chosen), 14)
        self.assertEqual(sum(r.arrival_ms < 120000 for r in chosen), 3)
        self.assertEqual(chosen, [r for r in rows if r in chosen])

    def test_w3_quotas_and_control_on_synthetic_window(self):
        # Match the W3 window size with synthetic pairs and independent requests.
        rows = [request(i, i * 200 if i < 503 else 120000 + (i - 503) * 170,
                        path=(i - 503 if 503 <= i < 535 else i,))
                for i in range(3199)]
        with redirect_stdout(io.StringIO()):
            data, audit = kv.prepare(rows, [7])
        self.assertEqual(audit['crossing'], 32)
        self.assertEqual(audit['rate'], 1)
        for mode in ('samples', 'controls'):
            info = audit[mode][0]
            self.assertEqual((info['total'], info['warmup'], info['n']), (1120, 176, 944))
        self.assertEqual(audit['samples'][0]['split_groups'], 0)
        self.assertGreater(audit['controls'][0]['split_groups'], 0)
        selected = {r.request_id for r in data[7]}
        self.assertEqual(data[7], [r for r in rows if r.request_id in selected])
        for i in range(32):
            self.assertEqual(i in selected, i + 503 in selected)


class TestAnonymousPack(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.trace = Path(temp.name) / 'synthetic.json.gz'
        records = []
        for i in range(40):
            # Tied arrivals, nonzero first offset, a cross-phase pair and a partial page.
            arrival = 12 + (i // 4) * 60000
            base = 100 * (1 if i == 8 else i + 1)
            records.append([arrival, 273, 2, i, [[base, 16], [base + 50, 1]], [0.5] * 40])
        records[7][0], records[8][0] = 119999, 120000
        self.pack = dict(
            version=1, seeds=list(range(7, 98, 10)), records=records,
            cohort=dict(model='qwen-plus', window='B', start_ms=1000000, end_ms=1600000,
                        requests=40, scored_requests=32, scored_input_tokens=32 * 273,
                        scored_output_tokens=64))

    def write_pack(self):
        self.trace.write_bytes(gzip.compress(json.dumps(self.pack).encode()))

    def test_relative_time_dense_ranges_and_anonymous_ordinals(self):
        self.write_pack()
        rows = cli.load_anonymous(self.trace)
        self.assertEqual([r.arrival_ms for r in rows], [r[0] for r in self.pack['records']])
        self.assertEqual([r.request_id for r in rows], list(map(str, range(40))))
        self.assertEqual(rows[0].sticky_bucket, 0)
        self.assertEqual(list(rows[0].pages), list(range(100, 116)) + [150])
        self.assertEqual(kv.families(rows)[0], [0, 8])

    def test_reject_invalid_records_and_inconsistent_metadata(self):
        for field, invalid in ((0, 13), (0, -1), (0, 600000), (3, 1000),
                               (4, [[1, 16]]), (4, [[1, 18]]), (4, [[0, 17]]),
                               (5, [0.5] * 39), (5, [1.0] * 40)):
            with self.subTest(field=field, invalid=invalid):
                row = self.pack['records'][0]
                original, row[field] = row[field], invalid
                self.write_pack()
                with self.assertRaises(ValueError):
                    cli.load_anonymous(self.trace)
                row[field] = original
        self.pack['cohort']['scored_requests'] -= 1
        self.write_pack()
        with self.assertRaises(ValueError):
            cli.load_anonymous(self.trace)

    def test_cli_exports_only_ordinal_masks_and_audit(self):
        self.write_pack()
        output = self.trace.parent / 'generated'
        with redirect_stdout(io.StringIO()):
            cli.main(['--trace', str(self.trace), '--output', str(output)])
        self.assertEqual({p.name for p in output.iterdir()}, {'sampling.json', 'masks.json'})
        masks = json.loads((output / 'masks.json').read_text())
        audit = json.loads((output / 'sampling.json').read_text())
        self.assertEqual(set(masks), set(map(str, range(10))))
        self.assertEqual(len(audit['samples']), 10)
        self.assertEqual(audit['crossing'], 1)
        for info in audit['samples']:
            indices = masks[str(info['sample'])]
            self.assertEqual(indices, sorted(set(indices)))
            self.assertEqual(len(indices), 14)
            self.assertEqual(sum(i < 8 for i in indices), 3)
            self.assertEqual(0 in indices, 8 in indices)
            self.assertEqual(info['sample_sha256'],
                             sha256(','.join(map(str, indices)).encode()).hexdigest())


if __name__ == '__main__':
    unittest.main()

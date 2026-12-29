"""Matched W2 sampling invariants on synthetic prefix paths."""
from collections import Counter
from dataclasses import replace
import json
import unittest

from .analyze import reusable_tokens
from .kv_sample import long_groups, paired_samples, select
from .workload import BLOCK, LONG, SHORT, Spec, sample_indices


def row(uid, at, length, family):
    # Two different continuations can share exactly the first 32K tokens.
    blocks = length // BLOCK
    prefix = tuple("shared" if i else f"prefix-{family}" for i in range(min(blocks, LONG // BLOCK)))
    return f"request-{uid}", at, length, prefix + (f"suffix-{uid}",) * (blocks - len(prefix))


class MatchedSamplingTests(unittest.TestCase):
    spec = Spec(0, window_ms=180_000, warmup_ms=60_000, sample_denominator=2, windows=2)

    def test_phase_counts_and_unchanged_short_and_middle_requests(self):
        lengths = (SHORT, SHORT + 1, LONG - 1, LONG, LONG + 1, LONG + 8192)
        rows = [row(i, i * 2500, lengths[i % len(lengths)], i % 7) for i in range(72)]
        for seed in (-3, 0, 17):
            spec = replace(self.spec, sample_seed=seed)
            for w in (0, 1):
                with self.subTest(seed=seed, window=w):
                    control, grouped, choice = select(rows, spec, w, candidates=8)
                    self.assertEqual(control, sample_indices(rows, spec))
                    self.assertEqual(grouped, sorted(set(grouped)))
                    self.assertEqual([i for i in control if rows[i][2] < LONG],
                                     [i for i in grouped if rows[i][2] < LONG])
                    phases = Counter(rows[i][1] >= spec.warmup_ms for i in grouped)
                    self.assertEqual(phases, {False: 12, True: 24})
                    self.assertIn(choice["chosen_candidate"], range(8))
                    first = select(rows, spec, w, candidates=1)[2]
                    self.assertLessEqual(choice["profile_distance"], first["profile_distance"])

    def test_groups_use_entire_prefix_and_cross_warmup(self):
        rows = [row("a", 59_999, LONG, 0), row("b", 59_999, LONG, 1),
                row("c", 60_000, LONG + BLOCK, 0), row("d", 60_001, LONG + BLOCK, 1)]
        # The families differ only in their first block, with a common suffix.
        self.assertCountEqual(long_groups(rows, self.spec), [([0], [2]), ([1], [3])])
        for seed in range(4):
            _, grouped, _ = select(rows, replace(self.spec, sample_seed=seed), 0, candidates=4)
            self.assertIn(grouped, ([0, 2], [1, 3]))

    def test_paired_seeds_keep_warm_history_and_anonymous_reports(self):
        windows = [[row(f"{w}-{i}", at, LONG + 1, i % 4)
                    for i, at in enumerate((1, 2, 3, 4, 60_000, 60_001, 60_002, 60_003))]
                   for w in range(2)]
        trials = list(paired_samples(windows, [[], []], self.spec, [7, 8, 7], candidates=4))
        self.assertEqual([spec.sample_seed for spec, _, _ in trials], [7, 8, 7])
        for spec, (control, grouped), audit in trials:
            for rows, old, new in zip(windows, control, grouped):
                self.assertEqual(old.ids, [rows[i][0] for i in sample_indices(rows, spec)])
                self.assertEqual(len(new.ids), 4)
                self.assertEqual(new.meta["scored"], 2)
            profile = audit["grouped"]
            control_long = audit["control"]["bands"]["long"]
            self.assertEqual(control_long["full_history_tokens"], 4 * LONG)
            self.assertLess(control_long["reusable_tokens"], 4 * LONG)
            self.assertEqual(profile["bands"]["long"]["reusable_tokens"], 4 * LONG)
            self.assertEqual(profile["bands"]["long"]["high_reuse_requests"], 4)
            self.assertEqual(profile["long_groups_including_warmup"]["partial"], 0)
            self.assertEqual(profile["long_groups_including_warmup"]["chosen"], 4)
            encoded = json.dumps(audit, allow_nan=False)
            for private in ("request-", "prefix-", "suffix-"):
                self.assertNotIn(private, encoded)
        self.assertEqual(trials[0][2], trials[2][2])
        self.assertEqual([d.ids for d in trials[0][1][1]], [d.ids for d in trials[2][1][1]])

    def test_partial_group_takes_earliest_rows_per_phase(self):
        # A single family cannot fit the exact half-up quotas of 2 warm and 3 scored.
        windows = [[row(f"{w}-{i}", at, LONG + 1, 0)
                    for i, at in enumerate((1, 2, 3, 60_000, 60_001, 60_002, 60_003, 60_004))]
                   for w in range(2)]
        _, (_, grouped), audit = next(paired_samples(windows, [[], []], self.spec, [1], 2))
        for sample in grouped:
            self.assertEqual(sample.arrival.tolist(), [1, 2, 60_000, 60_001, 60_002])
        groups = audit["grouped"]["long_groups_including_warmup"]
        self.assertEqual(groups["partial"], 2)
        self.assertEqual(groups["largest"], 5)
        self.assertEqual(groups["multi_request_long_rows"], 10)

    def test_full_sample_has_no_same_time_or_cross_window_history(self):
        spec = replace(self.spec, sample_denominator=1)
        windows = [[row(f"{w}-{i}", at, LONG, 0)
                    for i, at in enumerate((60_000, 60_000, 60_001))] for w in range(2)]
        _, pairs, audit = next(paired_samples(windows, [[], []], spec, [2], 3))
        for arm in pairs:
            for rows, sample in zip(windows, arm):
                self.assertEqual(sample.ids, [r[0] for r in rows])
        self.assertEqual(audit["control"], audit["original"])
        self.assertEqual(audit["grouped"], audit["original"])
        for window in audit["grouped"]["windows"]:
            # Only the last request sees an earlier prefix, less its logits block.
            self.assertEqual(window["long"]["reusable_tokens"], LONG - BLOCK)
            self.assertEqual(window["long"]["high_reuse_requests"], 1)

    def test_continuous_replay_preserves_both_arms_and_only_warms_once(self):
        # Keep the original 1/41 sample in each of the four selection strata.
        parts = [[row(f"{w}-{i}", (i // 41)*120_000 + i % 41 + .25,
                      LONG + (i % 2)*BLOCK, i % 9) for i in range(164)] for w in range(2)]
        single = Spec(0, sample_denominator=41)
        dual = Spec(0, sample_denominator=41, windows=2)
        def samples(spec):
            return next(paired_samples(parts, [[], []], spec, [7], candidates=8))
        _, before, audit_before = samples(dual)
        _, after, audit_after = samples(single)
        self.assertEqual(audit_before["selection"], audit_after["selection"])
        for (a, b), (merged,) in zip(before, after):
            self.assertEqual(merged.ids, a.ids + b.ids)
            self.assertEqual(merged.arrival.tolist(), a.arrival.tolist() + (b.arrival + 600_000).tolist())
            self.assertEqual(merged.lengths.tolist(), a.lengths.tolist() + b.lengths.tolist())
            self.assertEqual(merged.meta["scored"], a.meta["scored"] + b.meta["scored"] + 1)
            self.assertEqual(merged.meta["scored_rps"], 7/1080)
        for arm in ("control", "grouped"):
            self.assertEqual(audit_after[arm]["long_groups_including_warmup"],
                             audit_before[arm]["long_groups_including_warmup"])
            self.assertEqual(len(audit_after[arm]["windows"]), 1)

    def test_global_radix_shares_only_matching_prefixes_across_sampling_boundary(self):
        parts = [[row(0, 599_999, LONG, "b")],
                 [row(1, 0, LONG, "a"), row(2, 0, LONG, "b")]]
        _, pairs, audit = next(paired_samples(parts, [[], []], Spec(0, sample_denominator=1), [0], 1))
        for (sample,) in pairs:
            self.assertEqual(sample.arrival.tolist(), [599_999, 600_000, 600_000])
            self.assertEqual(reusable_tokens(sample).tolist(), [0, 0, LONG - BLOCK])
        self.assertEqual(audit["grouped"]["bands"]["long"]["reusable_tokens"], LONG - BLOCK)

    def test_partial_minutes_do_not_span_independent_windows(self):
        spec = Spec(0, window_ms=120_000, warmup_ms=30_000, sample_denominator=2, windows=2)
        windows = [[(f"req-{w}-{i}", at, BLOCK, (i,))
                    for i, at in enumerate((30_000, 90_000))] for w in range(2)]
        _, (_, grouped), audit = next(paired_samples(windows, [[], []], spec, [0], 4))
        self.assertEqual([d.arrival.tolist() for d in grouped], [[90_000], [90_000]])
        # Each window contributes a full minute and a 30s tail. The grouped
        # sample retains just the tail, so the four bins change from
        # [1/4, 1/4, 1/4, 1/4] to [0, 1/2, 0, 1/2].
        for metric in ("rps", "input_tokens_s"):
            self.assertEqual(audit["grouped"]["traffic"][metric]["minute_tv_pct"], 50)
        self.assertEqual(audit["grouped"]["long_groups_including_warmup"],
                         dict(chosen=0, partial=0, multi_request_long_rows=0, long_rows=0, largest=0))
        self.assertIsNone(audit["grouped"]["bands"]["long"]["potential_pct"])

    def test_no_long_rows_and_invalid_inputs(self):
        rows = [row(i, 60_000 + i, SHORT + i, i) for i in range(6)]
        old, new, detail = select(rows, self.spec, 0)
        self.assertEqual(new, old)
        self.assertEqual(detail["profile_distance"], 0)
        with self.assertRaisesRegex(ValueError, "candidate"):
            select(rows, self.spec, 0, candidates=0)
        with self.assertRaisesRegex(ValueError, "prefix"):
            long_groups([("broken", 60_000, LONG, (1,))], self.spec)


if __name__ == "__main__":
    unittest.main()

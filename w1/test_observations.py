"""Checks for W1's two independent routing signals and physical execution."""
from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace
import unittest

from simulator.frontier_cache import CacheReplay, PageRequest
from simulator.observations import Observations, PrefixTable, ServiceMeter
from simulator.policies.base import Load, PolicyConfig
from simulator.policies.engine import CACHE, FIXED
from simulator.policies.service.routing import choose_service
from simulator.simulation import Config, Job
from .workload import PrefixIndex


def request(tokens):
    return PageRequest("a", 0, tokens, 1, PrefixIndex().pages(list(range(tokens // 16)), tokens))


class PrefixTests(unittest.TestCase):
    def test_independent_probe_grids(self):
        req = request(768)
        service = PrefixTable(2, 100, service=True)
        engine = PrefixTable(2, 100, service=False)
        self.assertEqual([k for k, _ in service.keys(req)], [256, 384, 512, 768])
        self.assertEqual([k for k, _ in engine.keys(req)], [64, 128, 256, 512])
        service.publish(req, 0, 1)
        self.assertEqual(service.lookup(req, 1), [0, 1])
        self.assertEqual(engine.lookup(req, 1), [0, 0])
        engine.publish(req, 1, 0)
        self.assertEqual(engine.lookup(req, 2), [512/768, 0])
        other = replace(req, pages=req.pages[:24] + req.pages[24:])
        for i in range(24, len(other.pages)):
            other.pages[i] += 100
        self.assertEqual(service.lookup(other, 2), [0, 384/768])
        self.assertEqual(engine.lookup(other, 2), [256/768, 0])

    def test_reads_and_writes_extend_whole_key(self):
        req = request(256)
        table = PrefixTable(2, 10, service=True)
        table.publish(req, 0, 0)
        table.publish(req, 8, 1)
        self.assertEqual(table.lookup(req, 15), [1, 1])
        self.assertEqual(table.lookup(req, 24), [1, 1])
        self.assertEqual(table.lookup(req, 34), [0, 0])
        table.publish(req, 40, 0)
        table.publish(req, 50, 1)
        self.assertEqual(table.lookup(req, 51), [0, 1])

    def test_route_is_visible_before_work_is_done(self):
        model = SimpleNamespace(counters=defaultdict(int), chunk_ms=lambda *args: 10.)
        policy = PolicyConfig(revised=True, estimated=True, reported=True)
        sim = CacheReplay(Config(policy=policy, engines_per_service=1),
                          "cache_aware_pure", CACHE, 7, model=model)
        req = request(256)
        jobs = sim.run([req, replace(req, request_id="b", arrival_ms=1),
                        replace(req, request_id="c", arrival_ms=21)], 0, 100, warmup_ms=1)
        self.assertEqual(len({j.service for j in jobs}), 1)
        # The simulated engine still needs the last page to emit logits.
        self.assertEqual([j.reused for j in jobs], [0, 240, 240])
        for layer in ("service", "engine"):
            self.assertEqual(sim.diagnostics[layer + "_n"], 2)
            self.assertEqual(sim.diagnostics[layer + "_predicted"], 2)
            self.assertEqual(sim.diagnostics[layer + "_false"], 1)
            self.assertEqual(sim.diagnostics[layer + "_hit_ae"], 1 + 16/256)
        self.assertEqual(sim.diagnostics["load_ae"], .25)


class ReportTests(unittest.TestCase):
    def test_periodic_meter_and_completion_bins(self):
        meter = ServiceMeter([SimpleNamespace(engines=[None])], 1000, 50, True)
        state = {}
        job = Job(request(256), 0, 0, engine=0, reused=64)
        meter.read(0, state)
        meter.change(0, job, 1)  # arrival exactly on a tick, after the sample
        self.assertEqual(meter.read(50, state), [[0]])
        self.assertEqual(meter.read(1049, state), [[0]])
        self.assertEqual(meter.read(1050, state), [[1]])
        meter.change(5000, job, -1)  # completion at the tick, before sampling
        self.assertEqual(meter.read(5000, state), [[1]])
        self.assertNotIn("uncached", state)
        self.assertEqual(meter.read(5050, state), [[0]])
        self.assertEqual(state["uncached"], {1: {0: 192}})
        self.assertEqual(state["now_ms"], 5000)

    def test_engine_reports_independent_of_meter(self):
        policy = PolicyConfig(revised=True, reported=True, report_ms=1000, report_delay_ms=10)
        sim = CacheReplay(Config(policy=policy), "weighted", CACHE, 7, model=None)
        obs = Observations(sim, 0)
        req = request(256)
        service = sim.services[0]
        job = Job(req, 1, 0)
        service.engines[0].admit(job, 0, 1)
        service.queues[0].append(Job(req, 2, 0))
        self.assertEqual(obs.route(req, 10, 0)[1][0], Load(0, 0, 0, 0, 1, 0))
        self.assertEqual(obs.route(req, 11, 0)[1][0], Load(1, 256, 1, 256, 1, 0))
        self.assertEqual(obs.meter.prefills[0][0], 0)
        obs.route(req, 1010, 0)
        self.assertEqual(obs.meter.prefills[0][0], 1)

    def test_immediate_reports_and_independent_modes(self):
        req = request(128)
        for estimated in (False, True):
            for reported in (False, True):
                policy = PolicyConfig(revised=True, estimated=estimated, reported=reported, report_ms=0)
                sim = CacheReplay(Config(policy=policy), "weighted", FIXED, 7, model=None)
                obs = Observations(sim, 0)
                sim.services[0].engines[0].admit(Job(req, 0, 0), 0, 0)
                self.assertEqual(obs.route(req, 0, 0)[1][0].prefilling, 1)
                self.assertEqual(obs.diagnostics["load_ae"], 0)
                self.assertEqual(obs.diagnostics["service_n"], 0)
                self.assertEqual(obs.diagnostics["engine_n"], 0)


class BinPackTests(unittest.TestCase):
    def test_default_ties_explicit_tiers_and_fallback(self):
        policy = PolicyConfig(weights=(1, 2, 1), revised=True)
        idle = Load(0, 0, 0, 0, 0, 0)
        busy = replace(idle, queued=1)
        state = {}
        def choose(cfg, group):
            return choose_service("bin_pack", request(16), [[e] for e in group], cfg, .74, state)

        self.assertEqual(choose(replace(policy, revised=False), [idle]*3), 0)
        self.assertEqual(choose(policy, [idle]*3), 1)
        tiers = replace(policy, service_order=(0, 1, 0))
        self.assertEqual(choose(tiers, [idle]*3), 2)
        self.assertEqual(choose(tiers, [idle, idle, busy]), 0)
        self.assertEqual(choose(tiers, [busy]*3), 1)
        self.assertEqual(state["weighted_fallbacks"], 1)

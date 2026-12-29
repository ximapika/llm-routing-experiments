"""Public, token-only functional cases and W1 E3 admission settings."""
from __future__ import annotations

from array import array
from dataclasses import replace
import hashlib
import os
import random
import struct

# Must be read before importing the simulator constants.
os.environ.setdefault("LLM_ROUTING_HBM_MIB", "97871")
os.environ.setdefault("LLM_ROUTING_GPU_KV_TOKENS", "629824")
from simulator.constants import PAGE
from simulator.frontier_cache import PageRequest
from simulator.matrix import CONFIG
from simulator.policies import engine, service


def config(services=2, engines=2):
    """Original H20 W1 E3 settings except for the size of the deployment."""
    policy = replace(CONFIG.policy, weights=(1.,)*services, revised=True, reported=True,
                     estimated=True, pd_budget=False)
    return replace(CONFIG, policy=policy, engines_per_service=engines)


def policy(name, supported):
    for key, label in supported.items():
        if name in (key, label):
            return key
    raise ValueError(f"Expected one of {tuple(supported.values())}")


def preset(name):
    workload, first, second = name.split("-")
    return workload, policy(first, service.LABELS), policy(second, engine.LABELS)


def request(rid, at, tokens, output, **identity):
    # Each page identifies all of its ancestors. Ignore the partial tail.
    pages = array("Q")
    path = hashlib.blake2b(digest_size=8)
    for start in range(0, len(tokens)-PAGE+1, PAGE):
        path.update(struct.pack("<16I", *tokens[start:start+PAGE]))
        pages.append(int.from_bytes(path.digest(), "big"))
    return PageRequest(rid, at, len(tokens), output, pages, **identity)


def build(name):
    """Shared prefixes exist only within each deliberately constructed test family."""
    def prompt(seed, length):
        return random.Random(31819 + seed).choices(range(1000, 130000), k=length)

    jobs, prompts = [], {}
    def push(at, tokens, output, family):
        rid = f"r{len(jobs)}"
        prompts[rid] = tokens
        jobs.append(request(rid, at, tokens, output,
                            user_location=(family+.5)/16, affinity_bucket=family, sticky_bucket=family))

    if name == "calibrate":
        # Standalone, low queueing cases, including a chunk boundary, exact
        # replay, and a new continuation with partial prefix reuse.
        lengths = [1024, 2048, 4096, 9216, 512, 1536, 3072, 6144]
        for wave in range(3):
            for i, n in enumerate(lengths):
                tokens = prompt(i, n)
                if wave == 2:
                    tokens = tokens[:n//2] + prompt(100+i, 288+i)
                push(wave*9000 + i*1050, tokens, [8, 16, 24, 32][i%4], i)
    elif name == "burst":
        # Exercise nonempty reports at the service tick, queueing, multiple
        # simultaneous prefills, mixed batches and short completions.
        for i in range(24):
            family = i % 8
            at = (0 if i < 18 else 1150) + i*5
            length = [8192, 1024, 4096, 512, 2048, 3072, 1536, 768][family]
            tokens = prompt(family, length) + prompt(200+i, 33+i)
            push(at, tokens, [32, 16, 1, 9, 24][i%5], family)
    else:
        raise ValueError(f"Unknown case {name}")
    if sum(j.input_tokens + j.output_tokens + PAGE for j in jobs) > 629824:
        raise ValueError("Smoke cases must fit without host offload even on one GPU pool")
    return jobs, prompts


DEFAULT = ("calibrate-Cache-Cache", "burst-Cache-Cache", "burst-Weighted-Fixed")

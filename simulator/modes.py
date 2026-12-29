"""Keep policy semantics fixed across a two-by-two observation experiment."""
from dataclasses import replace
from pathlib import Path

from .constants import DRAM_PAGES, PAGE

MODES = ("e0", "e1", "e2", "e3")
DIAGNOSTICS = ("service_n", "service_predicted", "service_false", "service_hit_ae",
               "engine_n", "engine_predicted", "engine_false", "engine_hit_ae", "load_n", "load_ae")


def add_options(parser):
    parser.add_argument("--multi-prefill", action="store_true",
                        help="Fill each step's unused token budget with more prompts (native A100 only)")
    parser.add_argument("--a100-fit-work", type=Path,
                        help="New directory for the native A100 fit. Uses the measured 322816-token GPU KV limit.")
    parser.add_argument("--frontier-source", type=Path, help="Pinned Frontier checkout for --a100-fit-work")
    parser.add_argument("--mode", choices=("legacy", *MODES, "all"), default="legacy",
                        help="Original replay or revised policies. E1/E3 estimate hits, E2/E3 sample load.")
    parser.add_argument("--report-ms", type=float, default=1000., help="Service sampling interval (0 = live)")
    parser.add_argument("--report-delay-ms", type=float, default=0., help="Extra visibility lag at both layers")
    parser.add_argument("--prefix-ttl-ms", type=float, default=900_000.)
    parser.add_argument("--service-order", type=float, nargs="+", help="BinPack priorities, ties use weights")
    parser.add_argument("--dynamic-sorted", action="store_true", help="Use length-based Dynamic admission")
    parser.add_argument("--batch-queue-size", type=int, default=10, help="Queue limit used to derive thresholds")
    parser.add_argument("--length-window", type=float, nargs=5, metavar=("Z", "A", "B", "C", "D"))
    parser.add_argument("--extension-e", type=float, default=100.)
    parser.add_argument("--extension-f", type=float, default=100.)
    parser.add_argument("--length-steal-after", type=int, default=0)
    parser.add_argument("--legacy-pd", dest="pd_budget", action="store_false",
                        help="Use the original load-only PD selector in revised experiments")


def scenarios(args, base):
    if args.a100_fit_work is not None:
        from .frontier.profiles.a100.refit import GPU_KV_TOKENS
        base = replace(base, cache_tokens=GPU_KV_TOKENS + DRAM_PAGES * PAGE,
                       token_limit=min(base.token_limit, GPU_KV_TOKENS), multi_prefill=args.multi_prefill)
    elif args.multi_prefill or args.frontier_source is not None:
        raise ValueError("--multi-prefill and --frontier-source require --a100-fit-work DIR")
    modes = MODES if args.mode == "all" else (args.mode,)
    options = {k: getattr(args, k) for k in ("report_ms", "report_delay_ms", "prefix_ttl_ms",
               "dynamic_sorted", "batch_queue_size", "extension_e", "extension_f", "length_steal_after",
               "pd_budget")}
    for name in ("service_order", "length_window"):
        value = getattr(args, name)
        options[name] = tuple(value) if value is not None else None
    if args.mode == "legacy" and any(getattr(base.policy, k) != v for k, v in options.items()):
        raise ValueError("Use --mode e0, e1, e2, e3 or all to change the revised policy settings")
    cases = []
    for mode in modes:
        policy = replace(base.policy, revised=mode != "legacy", estimated=mode in ("e1", "e3"),
                         reported=mode in ("e2", "e3"), **options)
        path = args.output / mode if args.mode == "all" else args.output
        cases.append((mode, replace(base, policy=policy), path))
    return cases


def progress(results, total, name):
    for i, row in enumerate(results, 1):
        if i == total or i % 40 == 0:
            print(f"{name} {i}/{total}", flush=True)
        yield row

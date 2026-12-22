"""Experiment defaults. Policy order also defines the prefill-only C++ ABI."""
from .policies import engine, service
from .simulation import Config

ROUTES = tuple(service.LABELS)
ENGINES = tuple(engine.LABELS)
PREFILL_ENGINES = tuple(p for p in ENGINES if p != engine.STAGE)
REFERENCE = ("weighted", engine.FIXED)
CONTROL = ("cache_aware", engine.CACHE)
CONFIG = Config()
SEEDS = tuple(range(7, 98, 10))

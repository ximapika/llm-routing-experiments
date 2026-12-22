"""Shared experiment settings. Policy order also defines the W2 C++ ABI."""
from . import engine_ext, traffic_ext
from .constants import CHUNK
from .simulation import TRAFFIC, BATCHING, REFERENCE, Config

ROUTES = TRAFFIC + traffic_ext.TRAFFIC_EXTRA
ENGINES = BATCHING + engine_ext.BATCHING_EXTRA
CONTROL = ("cache_aware", "cache-aware-batching")
CONFIG = Config()
SEEDS = tuple(range(7, 98, 10))

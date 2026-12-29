"""vLLM V1 connector for the pinned LMCache 0.3.7 / Python 3.11 environment."""
from importlib.metadata import version
import sys

from lmcache.v1.token_database import TokenDatabase
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector import LMCacheConnectorV1


def configure_keys():
    # In 3.11, hash(None) depends on the process even with a fixed PYTHONHASHSEED.
    # LMCache sends chunk hashes from the scheduler to separate GPU processes.
    # Use an empty tuple for absent metadata on both sides of this text-only run.
    if version("lmcache") != "0.3.7" or sys.version_info[:2] != (3,11):
        raise RuntimeError("Recheck key compatibility before changing the LMCache environment")
    original = TokenDatabase._hash_tokens
    if getattr(original, "_w1_keys", False):
        return

    def hash_tokens(self, tokens, prefix_hash=None, extra_keys=None):
        return original(self, tokens, prefix_hash, () if extra_keys is None else extra_keys)

    hash_tokens._w1_keys = True
    TokenDatabase._hash_tokens = hash_tokens


class W1LocalConnector(LMCacheConnectorV1):
    def __init__(self, *args, **kwargs):
        configure_keys()
        super().__init__(*args, **kwargs)

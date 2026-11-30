from .base import OptionChainProvider, parse_occ_symbol
from .cboe import CboeProvider
from .schema import OptionChain, SchemaError
from .synthetic import HestonParams, SyntheticProvider

PROVIDERS = {"cboe": CboeProvider, "synthetic": SyntheticProvider}


def get_provider(name: str, **kwargs) -> OptionChainProvider:
    try:
        return PROVIDERS[name](**kwargs)
    except KeyError:
        raise ValueError(f"unknown provider {name!r}; choose from {sorted(PROVIDERS)}") from None


__all__ = [
    "CboeProvider", "HestonParams", "OptionChain", "OptionChainProvider", "SchemaError",
    "SyntheticProvider", "get_provider", "parse_occ_symbol",
]

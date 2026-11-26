"""DR Tulu 2 search environment and evaluation client."""

from importlib import import_module

__all__ = ["BrowseCompEnvironment", "load_environment"]


def __getattr__(name):
    # The service image can import drtulu2.services without the rollout stack.
    if name in __all__:
        return getattr(import_module("drtulu2.environment"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

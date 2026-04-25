from typing import Dict, List, Type

from omegaconf import DictConfig

from data.base import BaseDataModule

_DATASET_REGISTRY: Dict[str, Type[BaseDataModule]] = {}


def register_dataset(name: str):
    """Decorator to add a DataModule to the global registry.

    Usage::

        @register_dataset("wikitext")
        class WikiTextDataModule(BaseDataModule):
            ...
    """
    def decorator(cls: Type[BaseDataModule]) -> Type[BaseDataModule]:
        if name in _DATASET_REGISTRY:
            raise ValueError(f"Dataset '{name}' is already registered.")
        _DATASET_REGISTRY[name] = cls
        return cls
    return decorator


def build_dataset(cfg: DictConfig) -> BaseDataModule:
    name = cfg.name
    if name not in _DATASET_REGISTRY:
        raise KeyError(
            f"Dataset '{name}' not found. Available: {list_datasets()}"
        )
    return _DATASET_REGISTRY[name](cfg)


def list_datasets() -> List[str]:
    return sorted(_DATASET_REGISTRY.keys())


from data.datasets import language_modeling as _   # noqa: E402, F401
from data.datasets import msa_translation  as __  # noqa: E402, F401

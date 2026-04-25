from typing import Dict, List, Type

from omegaconf import DictConfig

from models.base import BaseModel

_MODEL_REGISTRY: Dict[str, Type[BaseModel]] = {}


def register_model(name: str):
    """Decorator to add a model class to the global registry.

    Usage::

        @register_model("transformer")
        class TransformerLM(BaseModel):
            ...
    """
    def decorator(cls: Type[BaseModel]) -> Type[BaseModel]:
        if name in _MODEL_REGISTRY:
            raise ValueError(f"Model '{name}' is already registered.")
        _MODEL_REGISTRY[name] = cls
        return cls
    return decorator


def build_model(cfg: DictConfig) -> BaseModel:
    """Instantiate a model from config using the registry.

    Expects cfg.model.name to match a registered model name.
    """
    name = cfg.name
    if name not in _MODEL_REGISTRY:
        available = list_models()
        raise KeyError(
            f"Model '{name}' not found. Available models: {available}"
        )
    return _MODEL_REGISTRY[name].from_config(cfg)


def list_models() -> List[str]:
    return sorted(_MODEL_REGISTRY.keys())


# Auto-import built-in model modules so decorators run
from models.transformer import model as _    # noqa: E402, F401
from models.mamba       import model as __   # noqa: E402, F401
from models.tiny_msa    import model as ___  # noqa: E402, F401

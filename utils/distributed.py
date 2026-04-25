from typing import Dict

import torch
import torch.distributed as dist


def is_main_process() -> bool:
    if not dist.is_available() or not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def get_rank() -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 0
    return dist.get_rank()


def get_world_size() -> int:
    if not dist.is_available() or not dist.is_initialized():
        return 1
    return dist.get_world_size()


def reduce_dict(input_dict: Dict[str, torch.Tensor], average: bool = True) -> Dict[str, torch.Tensor]:
    """All-reduce a dict of scalar tensors across all processes."""
    if get_world_size() < 2:
        return input_dict

    keys = sorted(input_dict.keys())
    values = torch.stack([input_dict[k].float() for k in keys])
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    if average:
        values /= get_world_size()
    return {k: v for k, v in zip(keys, values)}

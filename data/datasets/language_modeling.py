"""
Generic token-level language modeling dataset.
Works with any HuggingFace dataset that has a 'text' column.
"""
from typing import Dict, List, Optional

import torch
from datasets import load_dataset
from omegaconf import DictConfig
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from data import register_dataset
from data.base import BaseDataModule


class TokenizedDataset(Dataset):
    def __init__(self, tokens: torch.Tensor, seq_len: int):
        self.tokens = tokens
        self.seq_len = seq_len
        # Number of complete, non-overlapping windows
        self.n_samples = (len(tokens) - 1) // seq_len

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len + 1  # +1 so labels = input shifted by 1
        chunk = self.tokens[start:end]
        return {
            "input_ids": chunk[:-1],
            "labels": chunk[1:],
        }


@register_dataset("wikitext")
class WikiTextDataModule(BaseDataModule):
    """WikiText-103 tokenized with any HuggingFace tokenizer."""

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self._train_dataset: Optional[TokenizedDataset] = None
        self._val_dataset: Optional[TokenizedDataset] = None

    def setup(self) -> None:
        tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.get("tokenizer", "gpt2")
        )
        tokenizer.pad_token = tokenizer.eos_token

        dataset_name = self.cfg.get("hf_dataset", "wikitext")
        dataset_config = self.cfg.get("hf_config", "wikitext-103-raw-v1")

        raw = load_dataset(dataset_name, dataset_config)

        def tokenize(examples):
            return tokenizer(examples["text"], truncation=False, return_attention_mask=False)

        tokenized = raw.map(tokenize, batched=True, remove_columns=["text"])

        def flatten(split_name: str) -> torch.Tensor:
            ids = []
            for sample in tokenized[split_name]["input_ids"]:
                ids.extend(sample)
                ids.append(tokenizer.eos_token_id)
            return torch.tensor(ids, dtype=torch.long)

        seq_len = self.cfg.seq_len
        self._train_dataset = TokenizedDataset(flatten("train"), seq_len)
        self._val_dataset = TokenizedDataset(flatten("validation"), seq_len)

    def train_dataset(self) -> TokenizedDataset:
        return self._train_dataset

    def val_dataset(self) -> TokenizedDataset:
        return self._val_dataset


@register_dataset("text_file")
class TextFileDataModule(BaseDataModule):
    """Simple dataset from a local .txt file — useful for custom corpora."""

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self._train_dataset: Optional[TokenizedDataset] = None
        self._val_dataset: Optional[TokenizedDataset] = None

    def setup(self) -> None:
        tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.get("tokenizer", "gpt2")
        )
        tokenizer.pad_token = tokenizer.eos_token

        with open(self.cfg.train_file, encoding="utf-8") as f:
            train_text = f.read()
        with open(self.cfg.val_file, encoding="utf-8") as f:
            val_text = f.read()

        def encode(text: str) -> torch.Tensor:
            ids = tokenizer.encode(text)
            return torch.tensor(ids, dtype=torch.long)

        seq_len = self.cfg.seq_len
        self._train_dataset = TokenizedDataset(encode(train_text), seq_len)
        self._val_dataset = TokenizedDataset(encode(val_text), seq_len)

    def train_dataset(self) -> TokenizedDataset:
        return self._train_dataset

    def val_dataset(self) -> TokenizedDataset:
        return self._val_dataset

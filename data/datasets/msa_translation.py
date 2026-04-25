"""
DataModule for TinyMSA_DDTree_MT machine-translation dataset.

Expected data format (JSON):
    [
        {
            "src":  "source sentence tokens",
            "tgt":  "target sentence tokens",
            "docs": ["doc1 tokens", "doc2 tokens", ...]
        },
        ...
    ]

Required vocab files (JSON dicts mapping token → int):
    src_vocab_file, tgt_vocab_file

Config keys (configs/data/msa_translation.yaml):
    name, train_file, val_file, src_vocab_file, tgt_vocab_file,
    max_seq_len, max_docs, batch_size, eval_batch_size, num_workers
"""
import json
import sys
from typing import Any, Dict, List, Optional

import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from data import register_dataset
from data.base import BaseDataModule


# ─────────────────────────────────────────────────────────────────────────────
# Inline copies of SimpleTokenizer, MTWithRoutingDataset, Collator
# (avoids sys.path conflicts with the TinyMSA project's own 'models' package)
# ─────────────────────────────────────────────────────────────────────────────

class SimpleTokenizer:
    def __init__(self, vocab: dict):
        self.vocab         = vocab
        self.reverse_vocab = {v: k for k, v in vocab.items()}
        self.vocab_size    = len(vocab)
        self.pad_token_id  = vocab.get("<PAD>", vocab.get("<pad>", 0))
        self.sos_token_id  = vocab.get("<SOS>", vocab.get("<s>", 1))
        self.eos_token_id  = vocab.get("<EOS>", vocab.get("</s>", 2))
        self.unk_token_id  = vocab.get("<UNK>", vocab.get("<unk>", 3))

    def encode(self, text: str, max_length: int = None, truncation: bool = False) -> List[int]:
        tokens = text.strip().split()
        ids    = [self.vocab.get(t, self.unk_token_id) for t in tokens]
        ids    = [self.sos_token_id] + ids + [self.eos_token_id]
        if max_length and truncation and len(ids) > max_length:
            ids = ids[: max_length - 1] + [self.eos_token_id]
        return ids

    def decode(self, token_ids) -> str:
        skip   = {self.pad_token_id, self.sos_token_id, self.eos_token_id}
        tokens = [
            self.reverse_vocab[t]
            for t in token_ids
            if t in self.reverse_vocab and t not in skip
        ]
        return " ".join(tokens)


class MTWithRoutingDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        src_tokenizer: SimpleTokenizer,
        tgt_tokenizer: SimpleTokenizer,
        max_len: int = 64,
        max_docs: int = 5,
    ):
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        self.data          = list(data.values()) if isinstance(data, dict) else data
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_len  = max_len
        self.max_docs = max_docs

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item    = self.data[idx]
        src_ids = self.src_tokenizer.encode(item["src"], self.max_len, truncation=True)
        tgt_ids = self.tgt_tokenizer.encode(item["tgt"], self.max_len, truncation=True)

        doc_ids: List[List[int]] = []
        for d in item.get("docs", [])[: self.max_docs]:
            doc_ids.append(self.tgt_tokenizer.encode(d, self.max_len, truncation=True))
        while len(doc_ids) < self.max_docs:
            doc_ids.append([self.tgt_tokenizer.pad_token_id])

        return {"src": src_ids, "tgt": tgt_ids, "docs": doc_ids}


class MSACollator:
    def __init__(self, src_pad_id: int, tgt_pad_id: int):
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id

    @staticmethod
    def _pad(seq: List[int], max_len: int, pad_id: int) -> List[int]:
        return seq + [pad_id] * (max_len - len(seq))

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        max_src = max(len(x["src"]) for x in batch)
        max_tgt = max(len(x["tgt"]) for x in batch)
        max_doc = max(len(d) for x in batch for d in x["docs"])

        src_b, tgt_b, docs_b = [], [], []
        for item in batch:
            src_b.append(self._pad(item["src"], max_src, self.src_pad_id))
            tgt_b.append(self._pad(item["tgt"], max_tgt, self.tgt_pad_id))
            docs_b.append([self._pad(d, max_doc, self.tgt_pad_id) for d in item["docs"]])

        return {
            "src":  torch.tensor(src_b,  dtype=torch.long),
            "tgt":  torch.tensor(tgt_b,  dtype=torch.long),
            "docs": torch.tensor(docs_b, dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# DataModule
# ─────────────────────────────────────────────────────────────────────────────

@register_dataset("msa_translation")
class MSATranslationDataModule(BaseDataModule):
    """
    DataModule for TinyMSA machine translation datasets.
    Compatible with the distributed training framework's BaseDataModule interface.
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self._train: Optional[MTWithRoutingDataset] = None
        self._val:   Optional[MTWithRoutingDataset] = None
        self.src_tokenizer: Optional[SimpleTokenizer] = None
        self.tgt_tokenizer: Optional[SimpleTokenizer] = None

    def setup(self) -> None:
        with open(self.cfg.src_vocab_file, encoding="utf-8") as f:
            src_vocab = json.load(f)
        with open(self.cfg.tgt_vocab_file, encoding="utf-8") as f:
            tgt_vocab = json.load(f)

        self.src_tokenizer = SimpleTokenizer(src_vocab)
        self.tgt_tokenizer = SimpleTokenizer(tgt_vocab)

        max_seq  = self.cfg.get("max_seq_len", 64)
        max_docs = self.cfg.get("max_docs", 4)

        self._train = MTWithRoutingDataset(
            self.cfg.train_file, self.src_tokenizer, self.tgt_tokenizer, max_seq, max_docs
        )
        self._val = MTWithRoutingDataset(
            self.cfg.val_file, self.src_tokenizer, self.tgt_tokenizer, max_seq, max_docs
        )

    def train_dataset(self) -> MTWithRoutingDataset:
        return self._train

    def val_dataset(self) -> MTWithRoutingDataset:
        return self._val

    def collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        collator = MSACollator(
            self.src_tokenizer.pad_token_id,
            self.tgt_tokenizer.pad_token_id,
        )
        return collator(batch)

    # Override to set persistent_workers and drop_last (important for distributed)
    def train_dataloader(self) -> DataLoader:
        nw = self.cfg.get("num_workers", 4)
        return DataLoader(
            self.train_dataset(),
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=nw,
            persistent_workers=(nw > 0),
            pin_memory=self.cfg.get("pin_memory", True),
            collate_fn=self.collate_fn,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        nw = self.cfg.get("num_workers", 4)
        return DataLoader(
            self.val_dataset(),
            batch_size=self.cfg.get("eval_batch_size", self.cfg.batch_size),
            shuffle=False,
            num_workers=nw,
            persistent_workers=(nw > 0),
            pin_memory=self.cfg.get("pin_memory", True),
            collate_fn=self.collate_fn,
        )

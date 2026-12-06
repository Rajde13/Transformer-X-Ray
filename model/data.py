"""Multi30k German->English data and a shared SentencePiece BPE tokenizer."""
from __future__ import annotations

from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

PAD, BOS, EOS, UNK = 0, 1, 2, 3


def load_multi30k() -> dict[str, list[tuple[str, str]]]:
    """Returns {"train"|"validation"|"test": [(de, en), ...]}.

    Reads artifacts/multi30k.json when present (bundled for offline GPU runs), else the Hugging Face hub.
    """
    import json

    local = Path(__file__).resolve().parent.parent / "artifacts" / "multi30k.json"
    if local.exists():
        return {k: [tuple(p) for p in v] for k, v in json.loads(local.read_text(encoding="utf-8")).items()}
    from datasets import load_dataset

    ds = load_dataset("bentrevett/multi30k")
    return {split: [(r["de"], r["en"]) for r in ds[split]] for split in ds}


def train_tokenizer(pairs: list[tuple[str, str]], out_dir: Path, vocab_size: int = 8000) -> Path:
    import sentencepiece as spm

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = out_dir / "corpus.txt"
    with corpus.open("w", encoding="utf-8") as f:
        for de, en in pairs:
            f.write(de.strip() + "\n" + en.strip() + "\n")
    prefix = out_dir / "spm"
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=PAD,
        bos_id=BOS,
        eos_id=EOS,
        unk_id=UNK,
    )
    return prefix.with_suffix(".model")


class Tokenizer:
    def __init__(self, path: str | Path):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=str(path))

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        ids = self.sp.encode(text.strip())
        return ([BOS] if add_bos else []) + ids + [EOS]

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode([i for i in ids if i not in (PAD, BOS, EOS)])

    def pieces(self, ids: list[int]) -> list[str]:
        return [self.sp.id_to_piece(i) for i in ids]


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, pairs: list[tuple[str, str]], tok: Tokenizer, max_len: int = 128):
        self.items = []
        for de, en in pairs:
            s, t = tok.encode(de), tok.encode(en, add_bos=True)
            if len(s) <= max_len and len(t) <= max_len:
                self.items.append((torch.tensor(s), torch.tensor(t)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    src, tgt = zip(*batch)
    return pad_sequence(src, batch_first=True, padding_value=PAD), pad_sequence(tgt, batch_first=True, padding_value=PAD)

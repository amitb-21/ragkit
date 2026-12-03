"""Writes tests/fixtures/tokenizers/tiny-wordpiece.json: a tiny BERT-style WordPiece tokenizer.

It mimics the bge tokenizer's shape (lowercasing, accent stripping, [CLS]/[SEP], truncation at a
small length) so the tokenizer adapter can be tested without any download. Run once with
``python tests/fixtures/make_tiny_tokenizer.py``; the output is committed.
"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

VOCAB = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "hello",
    "world",
    "un",
    "##believ",
    "##able",
    "the",
    "cat",
    "sat",
    ".",
    ",",
    "clause",
    "1",
    "2",
]


def build() -> Tokenizer:
    tokenizer = Tokenizer(models.WordPiece({t: i for i, t in enumerate(VOCAB)}, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer.enable_truncation(max_length=16)
    return tokenizer


if __name__ == "__main__":
    target = Path(__file__).parent / "tokenizers" / "tiny-wordpiece.json"
    build().save(str(target))
    print(f"wrote {target}")

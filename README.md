# byte-bpe-tokenizer

A byte-level Byte Pair Encoding (BPE) tokenizer written from scratch in pure Python, with no dependencies. I built it to understand how language-model tokenizers actually work, and it feeds my [transformer language model](https://github.com/PandaOats/transformer-language-model).

## How it works

1. **Pre-tokenize:** split text into word chunks and punctuation runs, keeping whitespace as its own segment, and count how often each chunk appears.
2. **Start from bytes:** every chunk becomes its UTF-8 bytes, so the base vocabulary is the 256 byte values and no input is ever out of vocabulary.
3. **Train:** repeatedly merge the most frequent adjacent pair into a new token until the vocabulary reaches the target size. Pair counts are updated incrementally after each merge instead of being recounted from scratch.
4. **Encode and decode:** apply merges in the order they were learned; decoding joins the byte strings and replaces malformed UTF-8 safely.

## Usage

```python
from byte_bpe_tokenizer.bpe import split_count_text, train_bpe, encode, decode

counts = split_count_text("the cat sat on the mat. the cat ran!")
vocab, merges = train_bpe(counts, vocab_size=262)

ids = encode("the cat sat", merges)   # [258, 32, 259, 32, 260]
decode(ids, vocab)                    # "the cat sat"
```

`split_count_file` streams a text file line by line for training on larger corpora.

## Tests

51 pytest tests cover pre-tokenization, merge priority, overlapping matches, unseen Unicode, malformed UTF-8 and train/encode/decode round trips.

```sh
uv run pytest
```

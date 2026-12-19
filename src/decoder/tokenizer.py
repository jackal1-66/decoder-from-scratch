"""Byte-pair encoding (BPE), trained from scratch; no framework imports.

    python -m decoder.tokenizer train --text data/enwik8 --vocab-size 1024 --out bpe-1024.json

Start from the 256 bytes. Repeatedly find the most frequent pair of adjacent tokens in
the training text and make it a new token, until the vocabulary has ``vocab_size``
tokens. Encoding replays the merges in the order they were learned. Every byte sequence
stays encodable (the 256 bytes are always in the vocabulary), and decoding is
concatenation, so ``decode(encode(b)) == b`` for any bytes.

As in GPT-2, the text is first split into words (a letter run, a digit run or a
punctuation run, each with at most one leading space; or whitespace), and pairs never
cross a word boundary: merges then become pieces of words rather than fragments like
"e t", and each distinct word is processed once with its count, which makes training
fast. GPT-2's pattern uses Unicode classes (\\p{L}); this one works on bytes with ASCII
classes, so any non-ASCII byte counts as punctuation.

Ties between equally frequent pairs go to the smaller pair (by token ids), so training
is deterministic.
"""

import argparse
import heapq
import itertools
import json
import re
from array import array
from collections import Counter, defaultdict
from pathlib import Path

WORD = re.compile(rb" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")


def words(data: bytes) -> Counter[bytes]:
    return Counter(m.group() for m in WORD.finditer(data))


def merge(ids: list[int], pair: tuple[int, int], new: int) -> list[int]:
    """``ids`` with every occurrence of ``pair`` replaced by ``new``, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    """Byte-level BPE: ``merges[i]`` is the pair of token ids that makes token 256 + i."""

    def __init__(self, merges: list[tuple[int, int]]) -> None:
        self.merges = merges
        self.vocab = [bytes([b]) for b in range(256)]
        for i, (a, b) in enumerate(merges):
            if not (a < 256 + i and b < 256 + i):
                raise ValueError(f"merge {i} uses a token that does not exist yet: {(a, b)}")
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self._cache: dict[bytes, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, data: bytes, vocab_size: int) -> "Tokenizer":
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be at least 256, got {vocab_size}")
        counts = words(data)
        pieces = [list(w) for w in counts]  # each distinct word as token ids
        weight = list(counts.values())
        # Pair counts over all words, and which words contain each pair, kept up to date
        # as merges change the words, so a merge only revisits the words it touches.
        pair_counts: Counter[tuple[int, int]] = Counter()
        where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
        for w, ids in enumerate(pieces):
            for pair in itertools.pairwise(ids):
                pair_counts[pair] += weight[w]
                where[pair].add(w)
        # The most frequent pair comes from a heap of (-count, pair). Counts change as words
        # are merged; every change pushes a new entry, and stale entries (whose count is no
        # longer current) are skipped when they surface.
        heap = [(-c, pair) for pair, c in pair_counts.items()]
        heapq.heapify(heap)
        merges: list[tuple[int, int]] = []
        while 256 + len(merges) < vocab_size and heap:
            count, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) != -count:
                continue
            new = 256 + len(merges)
            merges.append(pair)
            changed: set[tuple[int, int]] = set()
            for w in where.pop(pair):
                old = pieces[w]
                for p in itertools.pairwise(old):
                    pair_counts[p] -= weight[w]
                    changed.add(p)
                pieces[w] = merge(old, pair, new)
                for p in zip(pieces[w], pieces[w][1:], strict=False):
                    pair_counts[p] += weight[w]
                    where[p].add(w)
                    changed.add(p)
            for p in changed:
                if pair_counts[p] > 0:
                    heapq.heappush(heap, (-pair_counts[p], p))
                else:
                    del pair_counts[p]
        return cls(merges)

    def _encode_word(self, word: bytes) -> list[int]:
        ids = self._cache.get(word)
        if ids is None:
            ids = list(word)
            while len(ids) > 1:
                # The earliest-learned merge present in the word comes first.
                pair = min(itertools.pairwise(ids),
                           key=lambda p: self.ranks.get(p, len(self.ranks)))  # fmt: skip
                if pair not in self.ranks:
                    break
                ids = merge(ids, pair, 256 + self.ranks[pair])
            self._cache[word] = ids
        return ids

    def encode(self, data: bytes) -> "array[int]":
        """Token ids of ``data``, as an ``array('i')`` (compact for 100 MB of text)."""
        out = array("i")
        for m in WORD.finditer(data):
            out.extend(self._encode_word(m.group()))
        return out

    def decode(self, ids: list[int]) -> bytes:
        return b"".join(self.vocab[i] for i in ids)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"merges": self.merges}) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Tokenizer":
        return cls([(a, b) for a, b in json.loads(path.read_text())["merges"]])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = p.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train", help="learn merges from the training part of a text")
    t.add_argument("--text", type=Path, required=True)
    t.add_argument("--vocab-size", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument(
        "--held-out",
        type=float,
        default=0.1,
        help="fraction at the end of the text left out, as decoder.train does (default 0.1)",
    )
    args = p.parse_args()
    data = args.text.read_text(encoding="utf-8").encode()  # as decoder.train.load_bytes
    data = data[: int(len(data) * (1 - args.held_out))]
    tokenizer = Tokenizer.train(data, args.vocab_size)
    tokenizer.save(args.out)
    sample = data[:100_000]
    print(json.dumps({"vocab_size": tokenizer.vocab_size,
                      "bytes_per_token": len(sample) / len(tokenizer.encode(sample))}))  # fmt: skip


if __name__ == "__main__":
    main()

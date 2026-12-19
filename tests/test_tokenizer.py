import itertools
import random
from collections import Counter
from pathlib import Path

import pytest

from decoder.tokenizer import WORD, Tokenizer, merge, words

TEXT = (b"the cat sat on the mat. the cat ate the rat! 1999 cats, 2000 rats...\n\n"
        b"  indented line\twith tab \xc3\xa9t\xc3\xa9 caf\xc3\xa9 ") * 20  # fmt: skip


def naive_train(data: bytes, vocab_size: int) -> list[tuple[int, int]]:
    """Recount every pair after every merge: slow, obviously right."""
    pieces = {w: list(w) for w in words(data)}
    counts = words(data)
    merges: list[tuple[int, int]] = []
    while 256 + len(merges) < vocab_size:
        pairs: Counter[tuple[int, int]] = Counter()
        for w, ids in pieces.items():
            for pair in itertools.pairwise(ids):
                pairs[pair] += counts[w]
        if not pairs:
            break
        pair = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(pair)
        pieces = {w: merge(ids, pair, 255 + len(merges)) for w, ids in pieces.items()}
    return merges


def test_merge_replaces_left_to_right() -> None:
    assert merge([1, 1, 1, 2, 1, 1], (1, 1), 9) == [9, 1, 2, 9]


def test_words_keep_every_byte() -> None:
    chunks = [m.group() for m in WORD.finditer(TEXT)]
    assert b"".join(chunks) == TEXT
    assert b" cat" in chunks and b" 1999" in chunks and b" \xc3\xa9" in chunks


@pytest.mark.parametrize("vocab_size", [256, 300, 400])
def test_training_matches_a_naive_reference(vocab_size: int) -> None:
    tokenizer = Tokenizer.train(TEXT, vocab_size)
    assert tokenizer.merges == naive_train(TEXT, vocab_size)
    if vocab_size > 256:
        assert tokenizer.merges[0] == (ord("a"), ord("t"))  # cat, sat, mat, rat, ate
    assert tokenizer.vocab_size <= vocab_size


def test_training_stops_when_no_pair_is_left() -> None:
    tokenizer = Tokenizer.train(b"ab ab ab", 1000)
    assert tokenizer.vocab[-1] == b" ab" and tokenizer.vocab_size == 258


def test_encoding_replays_the_merges_in_order() -> None:
    tokenizer = Tokenizer.train(TEXT, 400)
    for word in words(TEXT):
        ids = list(word)
        for i, pair in enumerate(tokenizer.merges):
            ids = merge(ids, pair, 256 + i)
        assert tokenizer.encode(word).tolist() == ids


def test_any_bytes_round_trip() -> None:
    tokenizer = Tokenizer.train(TEXT, 400)
    rng = random.Random(0)
    for data in [b"", TEXT, bytes(rng.randrange(256) for _ in range(5000)),
                 "naïve 日本語 emoji 🙂".encode()]:  # fmt: skip
        ids = tokenizer.encode(data)
        assert tokenizer.decode(list(ids)) == data
        assert all(0 <= i < tokenizer.vocab_size for i in ids)
    assert len(tokenizer.encode(TEXT)) < len(TEXT) / 2


def test_save_and_load(tmp_path: Path) -> None:
    tokenizer = Tokenizer.train(TEXT, 300)
    tokenizer.save(tmp_path / "bpe.json")
    loaded = Tokenizer.load(tmp_path / "bpe.json")
    assert loaded.merges == tokenizer.merges and loaded.vocab == tokenizer.vocab


def test_invalid_merges_and_sizes_are_rejected() -> None:
    with pytest.raises(ValueError, match="does not exist yet"):
        Tokenizer([(256, 1)])
    with pytest.raises(ValueError, match="at least 256"):
        Tokenizer.train(TEXT, 100)

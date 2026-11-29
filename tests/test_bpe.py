from collections import Counter
from pathlib import Path

import pytest

from byte_bpe_tokenizer.bpe import (
    calc_pair_frequency,
    decode,
    encode,
    encode_chunk_frequencies,
    merge_pair,
    merge_pair_with_counts,
    split_count_file,
    split_count_text,
    train_bpe,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", {}),
        (" \t\n", {}),
        ("hello hello", {"hello": 2}),
        (" a  b\n", {"a": 1, "b": 1}),
        ("hi, there!", {"hi": 1, ",": 1, "there": 1, "!": 1}),
        ("hi?!", {"hi": 1, "?!": 1}),
        ("hi! there ", {"hi": 1, "!": 1, "there": 1}),
        ("hi!!hi!!", {"hi": 2, "!!": 2}),
    ],
)
def test_split_count_text(text, expected):
    assert split_count_text(text) == expected


def test_split_count_text_accumulates_into_supplied_counter():
    chunk_freq = Counter()
    assert split_count_text("hi!! hi", chunk_freq) is chunk_freq
    assert chunk_freq == {"hi": 2, "!!": 1}
    assert split_count_text("hi!! there", chunk_freq=chunk_freq) is chunk_freq
    assert chunk_freq == {"hi": 3, "!!": 2, "there": 1}


def test_split_count_text_preserves_counter_for_whitespace():
    chunk_freq = Counter({"hi": 3, "!!": 2, "there": 1})
    assert split_count_text(" \t\n", chunk_freq) is chunk_freq
    assert chunk_freq == {"hi": 3, "!!": 2, "there": 1}


def test_split_count_text_creates_independent_counters():
    first_counts = split_count_text("hi!!")
    second_counts = split_count_text("hi!!", None)
    assert first_counts == second_counts == {"hi": 1, "!!": 1}
    assert first_counts is not second_counts


@pytest.fixture
def corpus_path(tmp_path: Path) -> str:
    file_path = tmp_path / "corpus.txt"
    file_path.write_bytes("café!!\r\n\r\ncafé?!\n🙄!!\rfin".encode("utf-8"))
    return str(file_path)


def test_split_count_file_handles_utf8_and_mixed_line_endings(corpus_path: str):
    assert split_count_file(corpus_path) == {
        "café": 2,
        "!!": 2,
        "?!": 1,
        "🙄": 1,
        "fin": 1,
    }


def test_split_count_file_accumulates_into_supplied_counter(corpus_path: str):
    chunk_freq = Counter({"café": 3, "existing": 1})
    assert split_count_file(corpus_path, chunk_freq=chunk_freq) is chunk_freq
    assert chunk_freq == {
        "café": 5,
        "existing": 1,
        "!!": 2,
        "?!": 1,
        "🙄": 1,
        "fin": 1,
    }


def test_split_count_file_handles_empty_file(tmp_path: Path):
    file_path = tmp_path / "empty.txt"
    file_path.write_bytes(b"")
    assert split_count_file(str(file_path)) == {}


def test_split_count_file_rejects_initial_line(corpus_path: str):
    with pytest.raises(TypeError):
        split_count_file(corpus_path, initial_line=1)


def test_split_count_file_raises_for_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        split_count_file(str(tmp_path / "missing.txt"))


def test_split_count_file_can_retry_after_late_decoding_error(tmp_path: Path):
    file_path = tmp_path / "corpus.txt"
    valid_lines = b"hi!!\n" * 10_000
    file_path.write_bytes(valid_lines + b"\xff")
    chunk_freq = Counter({"hi": 2, "existing": 1})

    with pytest.raises(UnicodeDecodeError):
        split_count_file(str(file_path), chunk_freq=chunk_freq)
    assert chunk_freq == {"hi": 2, "existing": 1}

    file_path.write_bytes(valid_lines)
    assert split_count_file(str(file_path), chunk_freq=chunk_freq) is chunk_freq
    assert chunk_freq == {"hi": 10_002, "!!": 10_000, "existing": 1}


@pytest.mark.parametrize(
    ("chunk_frequencies", "expected"),
    [
        ({}, {}),
        ({"abab": 2, "!": 3}, {(97, 98, 97, 98): 2, (33,): 3}),
        ({"é": 4, "🙄": 1}, {(195, 169): 4, (240, 159, 153, 132): 1}),
    ],
)
def test_encode_chunk_frequencies(chunk_frequencies, expected):
    assert encode_chunk_frequencies(chunk_frequencies) == expected


def test_encode_uses_earliest_merge_priority_without_changing_merges():
    merges = {(98, 99): 256, (97, 98): 257}
    original_merges = merges.copy()
    vocab = {byte_id: bytes([byte_id]) for byte_id in range(256)}
    vocab.update({256: b"bc", 257: b"ab"})

    encoded_ids = encode("abc", merges)

    assert encoded_ids == [97, 256]
    assert merges == original_merges
    assert b"".join(vocab[token_id] for token_id in encoded_ids).decode("utf-8") == "abc"


def test_encode_merges_overlapping_matches_left_to_right_then_repeats():
    merges = {(97, 97): 256, (256, 97): 257}
    vocab = {byte_id: bytes([byte_id]) for byte_id in range(256)}
    vocab.update({256: b"aa", 257: b"aaa"})

    encoded_ids = encode("aaa", merges)

    assert encoded_ids == [257]
    assert b"".join(vocab[token_id] for token_id in encoded_ids).decode("utf-8") == "aaa"


def test_encode_handles_empty_input():
    assert encode("", {(97, 98): 256}) == []


def test_encode_preserves_unseen_unicode_as_utf8_bytes():
    text = "café🙄"
    vocab, merges = train_bpe(Counter({"ab": 2}), 257)

    encoded_ids = encode(text, merges)

    assert encoded_ids == list(text.encode("utf-8"))
    assert b"".join(vocab[token_id] for token_id in encoded_ids).decode("utf-8") == text


def test_train_encode_decode_round_trip_with_whitespace_and_unseen_unicode():
    training_text = "hello world hello tokenizer"
    text = "hello  world\t\n café 🙄"
    vocab, merges = train_bpe(split_count_text(training_text), 270)

    assert decode(encode(text, merges), vocab) == text


def test_decode_replaces_malformed_utf8():
    vocab = {
        256: b"valid ",
        257: b"\xff",
        258: b" text",
    }

    assert decode([256, 257, 258], vocab) == "valid � text"


def test_encode_preserves_whitespace_as_unmerged_base_bytes():
    text = "a  \t\nb"
    merges = {(97, 32): 256, (32, 32): 257, (10, 98): 258}
    vocab = {byte_id: bytes([byte_id]) for byte_id in range(256)}
    vocab.update({256: b"a ", 257: b"  ", 258: b"\nb"})

    encoded_ids = encode(text, merges)

    assert encoded_ids == list(text.encode("utf-8"))
    assert b"".join(vocab[token_id] for token_id in encoded_ids).decode("utf-8") == text


def test_encode_keeps_punctuation_runs_separate_from_text_chunks():
    text = "ab!!cd"
    merges = {
        (97, 98): 256,
        (33, 33): 257,
        (99, 100): 258,
        (256, 257): 259,
        (257, 258): 260,
    }
    vocab = {byte_id: bytes([byte_id]) for byte_id in range(256)}
    vocab.update({256: b"ab", 257: b"!!", 258: b"cd", 259: b"ab!!", 260: b"!!cd"})

    encoded_ids = encode(text, merges)

    assert encoded_ids == [256, 257, 258]
    assert b"".join(vocab[token_id] for token_id in encoded_ids).decode("utf-8") == text


def test_train_then_encode_repeated_chunks():
    text = "abc abc"
    chunk_freq = split_count_text("abc abc abc ab")
    vocab, merges = train_bpe(chunk_freq, 258)

    encoded_ids = encode(text, merges)

    assert encoded_ids == [257, 32, 257]
    assert b"".join(vocab[token_id] for token_id in encoded_ids).decode("utf-8") == text


def test_train_then_encode_punctuation_runs():
    text = "hi!!hi"
    chunk_freq = split_count_text(text)
    vocab, merges = train_bpe(chunk_freq, 258)

    encoded_ids = encode(text, merges)

    assert encoded_ids == [256, 257, 256]
    assert b"".join(vocab[token_id] for token_id in encoded_ids).decode("utf-8") == text


def test_train_then_encode_preserves_exact_whitespace():
    text = "ab  \t\nab"
    chunk_freq = split_count_text("ab ab")
    vocab, merges = train_bpe(chunk_freq, 257)

    encoded_ids = encode(text, merges)

    assert encoded_ids == [256, 32, 32, 9, 10, 256]
    assert b"".join(vocab[token_id] for token_id in encoded_ids).decode("utf-8") == text


@pytest.mark.parametrize(
    ("encoded_freq", "expected"),
    [
        ({}, {}),
        ({(97,): 3}, {}),
        ({(97, 98, 97, 98): 3}, {(97, 98): 6, (98, 97): 3}),
        ({(97, 97, 97): 2}, {(97, 97): 4}),
        ({(256, 257): 1}, {(256, 257): 1}),
    ],
)
def test_calc_pair_frequency(encoded_freq, expected):
    assert calc_pair_frequency(encoded_freq) == expected


@pytest.mark.parametrize(
    ("token_ids", "pair", "expected"),
    [
        ([], (97, 98), []),
        ([97], (97, 98), [97]),
        ([97, 98, 97, 98], (97, 98), [256, 256]),
        ([99, 97, 98, 100], (97, 98), [99, 256, 100]),
        ([97, 97, 97], (97, 97), [256, 97]),
    ],
)
def test_merge_pair(token_ids, pair, expected):
    assert merge_pair(token_ids, pair, 256) == expected


@pytest.mark.parametrize(
    ("token_ids", "pair", "freq", "expected_ids", "expected_changes"),
    [
        ([1, 1, 1, 1], (1, 1), 5, [256, 256], {(1, 1): -15, (256, 256): 5}),
        ([1, 1, 1], (1, 1), 2, [256, 1], {(1, 1): -4, (256, 1): 2}),
        (
            [3, 1, 2, 4], (1, 2), 3, [3, 256, 4],
            {(3, 1): -3, (1, 2): -3, (2, 4): -3, (3, 256): 3, (256, 4): 3},
        ),
        ([1, 2], (2, 1), 4, [1, 2], {}),
    ],
)
def test_merge_pair_with_counts(token_ids, pair, freq, expected_ids, expected_changes):
    merged_ids, changes = merge_pair_with_counts(token_ids, pair, 256, freq)

    assert merged_ids == expected_ids
    assert dict(changes) == expected_changes


def test_train_bpe_weights_repeated_chunks_across_text_and_file(tmp_path: Path):
    file_path = tmp_path / "training.txt"
    file_path.write_text("abc abc ab", encoding="utf-8")
    chunk_freq = split_count_text("xyxy abc")
    split_count_file(str(file_path), chunk_freq=chunk_freq)

    vocab, merges = train_bpe(chunk_freq, 258)

    assert len(vocab) == 258
    assert vocab[256] == b"ab"
    assert vocab[257] == b"abc"
    assert merges == {(97, 98): 256, (256, 99): 257}
    assert chunk_freq == {"xyxy": 1, "abc": 3, "ab": 1}


def test_train_bpe_stops_when_no_pairs_remain():
    chunk_freq = split_count_text("x! y?")
    vocab, merges = train_bpe(chunk_freq, 300)
    assert vocab == {byte_id: bytes([byte_id]) for byte_id in range(256)}
    assert merges == {}


def test_train_bpe_finishes_overlapping_merges_before_selecting_next_pair():
    vocab, merges = train_bpe(Counter({"aaaa": 5}), 300)

    assert merges == {(97, 97): 256, (256, 256): 257}
    assert vocab[257] == b"aaaa"


def test_train_bpe_breaks_ties_with_lexicographically_larger_pair():
    vocab, merges = train_bpe(Counter({"abac": 1}), 257)

    assert merges == {(98, 97): 256}
    assert vocab[256] == b"ba"


def test_train_bpe_ignores_non_positive_chunk_counts():
    chunk_freq = Counter({"ab": 0, "ef": -2})

    vocab, merges = train_bpe(chunk_freq, 260)

    assert vocab == {byte_id: bytes([byte_id]) for byte_id in range(256)}
    assert merges == {}
    assert chunk_freq == {"ab": 0, "ef": -2}


def test_train_bpe_stops_after_positive_chunks_have_no_pairs():
    vocab, merges = train_bpe(Counter({"ab": 0, "cd": 1}), 260)

    assert len(vocab) == 257
    assert vocab[256] == b"cd"
    assert merges == {(99, 100): 256}

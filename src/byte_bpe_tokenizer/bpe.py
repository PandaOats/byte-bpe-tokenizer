import string
from collections import Counter
from collections.abc import Sequence

# Count word chunks and punctuation runs while skipping whitespace 
def split_count_text(text: str, chunk_freq: Counter[str] | None = None) -> Counter[str]:
    freq = Counter() if chunk_freq is None else chunk_freq

    current_chunk_start = 0
    walker = 0

    while walker < len(text):
        if text[walker] in string.whitespace:
            if current_chunk_start != walker:
                freq[text[current_chunk_start:walker]] += 1
            
            walker += 1
            while walker < len(text) and text[walker] in string.whitespace:
                walker += 1
            
            current_chunk_start = walker

        elif text[walker] in string.punctuation:
            if current_chunk_start != walker:
                freq[text[current_chunk_start:walker]] += 1

            current_chunk_start = walker
            walker += 1
            while walker < len(text) and text[walker] in string.punctuation:
                walker += 1
            freq[text[current_chunk_start:walker]] += 1

            current_chunk_start = walker

        else: 
            walker += 1

    if current_chunk_start != len(text):
        freq[text[current_chunk_start:walker]] += 1
            

    return freq


def split_count_file(file_path: str, initial_line: int = 0, chunk_freq: Counter[str] | None = None) -> Counter[str]:
    file_counts: Counter[str] = Counter()

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            split_count_text(line, file_counts)

    if chunk_freq is None:
        return file_counts

    chunk_freq.update(file_counts)
    return chunk_freq

# Convert chunk keys into byte-ID tuples, keeping their frequencies
def encode_chunk_frequencies(chunk_frequencies: dict[str, int]) -> dict[tuple[int, ...], int]:
    encoded_freq = dict()
    for key, value in chunk_frequencies.items():
        encoded_freq[tuple(key.encode("utf-8"))] = value

    return encoded_freq

# Count the occurences of pair of neighboring token IDs
def calc_pair_frequency(encoded_freq: dict[tuple[int, ...], int]) -> Counter[tuple[int, int]]:
    pair_freq = Counter()
    for encodings, freq in encoded_freq.items():
        for i in range(len(encodings) - 1):
            pair_freq[encodings[i], encodings[i + 1]] += freq

    return pair_freq

# Replace token_ids matches of a pair with a new token ID
def merge_pair(token_ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    merged_ids, _ = merge_pair_with_counts(token_ids, pair, new_id)
    return merged_ids

# Merge left to right and return the signed, weighted pair count changes
def merge_pair_with_counts(
    token_ids: Sequence[int],
    pair: tuple[int, int],
    new_id: int,
    freq: int | None = None,
) -> tuple[list[int], Counter[tuple[int, int]]]:
    merged_ids = []
    pair_changes: Counter[tuple[int, int]] = Counter()
    left_id, right_id = pair

    length = len(token_ids)
    i = 0
    while i < length:
        if token_ids[i] == left_id and i + 1 < length and token_ids[i + 1] == right_id:
            if freq is not None:
                pair_changes[pair] -= freq
                if merged_ids:
                    prev_id = merged_ids[-1]
                    pair_changes[prev_id, left_id] -= freq
                    pair_changes[prev_id, new_id] += freq

                if i + 2 < length:
                    next_id = token_ids[i + 2]
                    pair_changes[right_id, next_id] -= freq
                    pair_changes[new_id, next_id] += freq

            merged_ids.append(new_id)
            i += 2
        else:
            merged_ids.append(token_ids[i])
            i += 1

    # removes entries with values = 0
    if pair_changes:
        pair_changes = Counter({pair: change for pair, change in pair_changes.items() if change})

    return merged_ids, pair_changes

# Train vocabulary up to vocab_size
def train_bpe(chunk_freq: Counter[str], vocab_size: int) -> tuple[dict[int, bytes], dict[tuple[int, int], int]]:
    vocab = {byte_id: bytes([byte_id]) for byte_id in range(256)}
    merges: dict[tuple[int, int], int] = dict()

    positive_chunk_freq = {
        chunk: freq for chunk, freq in chunk_freq.items() if freq > 0
    }
    encoded_freq = encode_chunk_frequencies(positive_chunk_freq)
    if len(vocab) >= vocab_size:
        return vocab, merges

    pair_freq = calc_pair_frequency(encoded_freq)

    while len(vocab) < vocab_size and pair_freq:
        best_pair = max(pair_freq, key=lambda pair: (pair_freq[pair], vocab[pair[0]], vocab[pair[1]]))

        new_id = len(vocab)
        merges[best_pair] = new_id

        left_id, right_id = best_pair
        vocab[new_id] = vocab[left_id] + vocab[right_id]

        merged_freq = dict()
        pair_changes: Counter[tuple[int, int]] = Counter()
        for token_ids, freq in encoded_freq.items():
            merged_ids, changes = merge_pair_with_counts(token_ids, best_pair, new_id, freq)
            merged_freq[tuple(merged_ids)] = freq
            if changes:
                pair_changes.update(changes)

        for pair, change in pair_changes.items():
            pair_freq[pair] += change
            if pair_freq[pair] == 0:
                del pair_freq[pair]
        encoded_freq = merged_freq

    return vocab, merges

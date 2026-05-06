"""
Byte-Pair Encoding (BPE) — minimal implementation.

Training learns a list of merge rules from a corpus.
Tokenization applies those rules in order to new text.
"""

from collections import defaultdict

CORPUS = [
    "hug hug hug hug hug hug hug hug hug hug",
    "pug pug pug pug pug",
    "pun pun pun pun pun pun pun pun pun pun pun pun",
    "bun bun bun bun",
    "hugs hugs hugs hugs hugs",
]


def build_word_freqs(corpus: list[str]) -> dict[str, int]:
    """
    Count whitespace-delimited word occurrences across the corpus.

    This table is consumed by compute_pair_freqs to weight pair counts.
    Without it, scoring pairs would require re-scanning the raw text
    on every training iteration.
    """
    freqs: dict[str, int] = defaultdict(int)
    for sentence in corpus:
        for word in sentence.split():
            freqs[word] += 1
    return dict(freqs)


def build_base_vocab(word_freqs: dict[str, int]) -> list[str]:
    """
    Initial vocabulary: every unique character in the corpus.

    Starting from characters guarantees full coverage — any training
    word can be expressed as a sequence of base-vocab tokens.
    """
    chars: set[str] = set()
    for word in word_freqs:
        for char in word:
            chars.add(char)
    return sorted(chars)


def build_splits(word_freqs: dict[str, int]) -> dict[str, list[str]]:
    """
    Map each word to its current token list.

    This dict is the central mutable state during training. Each entry
    starts as a list of single characters and shrinks as merges are
    applied (e.g. ['h','u','g'] -> ['h','ug'] -> ['hug']).
    """
    return {word: list(word) for word in word_freqs}


def compute_pair_freqs(
    splits: dict[str, list[str]],
    word_freqs: dict[str, int],
) -> dict[tuple[str, str], int]:
    """
    Count adjacent token pairs across all words, weighted by word frequency.

    The += freq (not += 1) is the entire reason word_freqs exists.
    A pair inside "the" with freq 100 contributes 100 to its count.
    """
    pair_freqs: dict[tuple[str, str], int] = defaultdict(int)
    for word, freq in word_freqs.items():
        split = splits[word]
        for i in range(len(split) - 1):
            pair = (split[i], split[i + 1])
            pair_freqs[pair] += freq
    return pair_freqs


def merge_pair(
    a: str,
    b: str,
    splits: dict[str, list[str]],
    word_freqs: dict[str, int],
) -> dict[str, list[str]]:
    """
    Replace every consecutive [a, b] in every word's split with [a+b].

    Implementation notes:
      - while loop, not for loop: after a merge at position i, we stay
        at i instead of advancing. This handles consecutive matches like
        ['x','y','x','y'] with rule (x,y) correctly in one pass.
      - splits[word] = split is required at the end because list slicing
        creates a NEW list each iteration; the local 'split' is rebound
        to it, but splits[word] still points to the original.
    """
    for word in word_freqs:
        split = splits[word]
        i = 0
        while i < len(split) - 1:
            if split[i] == a and split[i + 1] == b:
                split = split[:i] + [a + b] + split[i + 2:]
                # do NOT increment i — re-check this position
            else:
                i += 1
        splits[word] = split
    return splits


def train_bpe(
    corpus: list[str],
    target_vocab_size: int,
) -> tuple[list[str], dict[tuple[str, str], str]]:
    """
    Greedy BPE training. Returns (vocab, merges).

    On each iteration: score all pairs, pick the highest-frequency one,
    apply the merge, record the rule, extend the vocabulary. Stops when
    the target vocab size is reached or no pairs remain.

    `merges` is an insertion-ordered dict because tokenize() applies
    rules in the order they were learned. Python 3.7+ dicts preserve
    insertion order, so a plain dict is sufficient.
    """
    word_freqs = build_word_freqs(corpus)
    vocab = build_base_vocab(word_freqs)
    splits = build_splits(word_freqs)
    merges: dict[tuple[str, str], str] = {}

    while len(vocab) < target_vocab_size:
        pair_freqs = compute_pair_freqs(splits, word_freqs)
        if not pair_freqs:
            # No pairs left — every word is a single token. Stop early
            # rather than infinite-loop trying to reach target_vocab_size.
            break

        best_pair = max(pair_freqs, key=pair_freqs.get)
        new_token = best_pair[0] + best_pair[1]
        splits = merge_pair(best_pair[0], best_pair[1], splits, word_freqs)
        merges[best_pair] = new_token
        vocab.append(new_token)

    return vocab, merges


def tokenize(text: str, merges: dict[tuple[str, str], str]) -> list[str]:
    """
    Apply learned merge rules to new text.

    Returns a flat list of tokens. Characters that were never seen during
    training pass through unchanged here — in standard BPE they would be
    replaced with [UNK]; in byte-level BPE this case never arises because
    the base vocab is the full 256-byte space.
    """
    words = text.split()

    # list[list[str]] — one sublist per word. Keeping word boundaries
    # explicit prevents merges from crossing them. A flat list would let
    # rules like ("g","p") fire across "hug pug".
    splits = [list(word) for word in words]

    # merges.items() iterates in insertion order = order learned during
    # training = priority order. Earlier rules take precedence.
    for (a, b), merged in merges.items():
        for idx in range(len(splits)):
            split = splits[idx]
            i = 0
            while i < len(split) - 1:
                if split[i] == a and split[i + 1] == b:
                    split = split[:i] + [merged] + split[i + 2:]
                else:
                    i += 1
            splits[idx] = split

    # Flatten list[list[str]] -> list[str]
    return [token for word_tokens in splits for token in word_tokens]


if __name__ == "__main__":
    vocab, merges = train_bpe(CORPUS, target_vocab_size=13)
    print(vocab)
    print(merges)
    print(tokenize("hug bug unhug", merges))
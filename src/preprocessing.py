"""Tweet-specific regex, NLTK tokenization, and frequency helpers (Tasks 3-6)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

from nltk.tokenize import TweetTokenizer

REDUNDANT_TERMS: frozenset[str] = frozenset({"amp", "rt"})
HANDLE_RE = re.compile(r"@\w+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")


def build_tweet_tokenizer() -> TweetTokenizer:
    """Return a deterministic NLTK TweetTokenizer for CEP2 preprocessing."""
    return TweetTokenizer(preserve_case=False, reduce_len=True, strip_handles=False)


def clean_tweet_tokens(
    text: str,
    stop_words: Iterable[str],
    tokenizer: TweetTokenizer | None = None,
    redundant_terms: Iterable[str] = REDUNDANT_TERMS,
) -> list[str]:
    """Normalize a tweet and return filtered alphabetic tokens of length > 1."""
    tok = tokenizer or build_tweet_tokenizer()
    stop_set = set(stop_words)
    redundant_set = {t.lower() for t in redundant_terms}

    normalized = str(text).lower()
    normalized = HANDLE_RE.sub(" ", normalized)
    normalized = URL_RE.sub(" ", normalized)
    normalized = normalized.replace("#", " ")

    tokens = tok.tokenize(normalized)
    return [
        term
        for term in tokens
        if term.isalpha() and len(term) > 1 and term not in stop_set and term not in redundant_set
    ]


def clean_tweets_corpus(
    tweets: Iterable[str],
    stop_words: Iterable[str],
    redundant_terms: Iterable[str] = REDUNDANT_TERMS,
) -> tuple[list[list[str]], list[str]]:
    """Clean an iterable of tweets into token lists and space-joined strings."""
    tok = build_tweet_tokenizer()
    stop_set = set(stop_words)
    redundant_set = {t.lower() for t in redundant_terms}

    token_lists = [
        clean_tweet_tokens(tweet, stop_set, tokenizer=tok, redundant_terms=redundant_set)
        for tweet in tweets
    ]
    joined_texts = [" ".join(tokens) for tokens in token_lists]
    return token_lists, joined_texts


def get_top_terms(token_lists: Iterable[Iterable[str]], top_n: int = 10) -> list[tuple[str, int]]:
    """Flatten tokenized tweets and return the top N most common terms."""
    counter: Counter[str] = Counter()
    for tokens in token_lists:
        counter.update(tokens)
    return counter.most_common(top_n)
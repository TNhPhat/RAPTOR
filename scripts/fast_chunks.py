"""Skip cl100k boundary candidates that cannot fit while preserving frozen spans."""

import re
from bisect import bisect_left, bisect_right

from raptor_bench.indexing import Node


def spans(text, tokenizer, limit):
    boundaries = sorted({m.end() for m in re.finditer(r"(?<=[.!?])\s+|\n+", text)} | {len(text)})
    # cl100k can attach whitespace to a token but cannot merge two ASCII-word-bearing
    # runs across an ASCII space, tab, or line break. Each marked run needs one token.
    markers = []
    for match in re.finditer(r"[^ \t\r\n]+", text):
        ascii_word = re.search(r"[A-Za-z0-9]", match.group())
        if ascii_word:
            markers.append(match.start() + ascii_word.start())
    output, start = [], 0
    while start < len(text):
        first = bisect_left(markers, start)
        cap = markers[first + limit] if first + limit < len(markers) else len(text)
        candidates = boundaries[bisect_right(boundaries, start) : bisect_right(boundaries, cap)]
        end = next(
            (e for e in reversed(candidates) if tokenizer.count(text[start:e]) <= limit), start
        )
        if end == start:
            low, high = start + 1, len(text)
            while low <= high:
                middle = (low + high) // 2
                if tokenizer.count(text[start:middle]) <= limit:
                    end, low = middle, middle + 1
                else:
                    high = middle - 1
            if end == start:
                raise ValueError("A source character exceeds the token budget")
        if text[start:end].strip():
            output.append((start, end))
        start = end
    return output


def export_leaves(source, encoder, tokenizer, limit):
    offsets = spans(source.text, tokenizer, limit)
    if not offsets:
        raise ValueError("No nonblank source chunks")
    texts = [source.text[start:end] for start, end in offsets]
    vectors = encoder.encode(texts)
    return [
        Node(f"leaf-{i}", text, vector.tolist(), 0, source_ids=[source.id], start=a, end=b)
        for i, ((a, b), text, vector) in enumerate(zip(offsets, texts, vectors, strict=True))
    ]

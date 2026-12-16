from collections import defaultdict, deque
from difflib import SequenceMatcher

from rapidfuzz.fuzz import ratio


class Candidates:
    """Exact keys plus bounded character blocks for large corpora."""

    def __init__(self):
        self.texts = {}
        self.buckets = defaultdict(lambda: deque(maxlen=16))

    @staticmethod
    def keys(text):
        width = 5 if len(text) > 20 else 3
        return {
            text[i : i + width]
            for i in range(0, len(text) - width + 1, max(1, len(text) // 12))
        }

    def matches(self, text):
        if not text:
            return
        if text in self.texts:
            yield self.texts[text]
            return
        if len(self.texts) < 100:
            for other, value in self.texts.items():
                if SequenceMatcher(None, text, other).ratio() >= 0.78:
                    yield value
        else:
            possible = set()
            for k in self.keys(text):
                possible.update(self.buckets.get(k, ()))
            for other in sorted(possible):
                if ratio(text, other, score_cutoff=78):
                    yield self.texts[other]

    def add(self, text, value):
        if not text or text in self.texts:
            return
        self.texts[text] = value
        for key in self.keys(text):
            self.buckets[key].append(text)

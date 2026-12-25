"""Okapi BM25 over an inverted index."""
import math
import re
from collections import Counter, defaultdict


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs, k1=0.9, b=0.4):
        self.ids = list(docs)
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)
        self.lengths = []
        for i, doc_id in enumerate(self.ids):
            counts = Counter(tokenize(docs[doc_id]))
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        self.avg = sum(self.lengths) / len(self.lengths)

    def search(self, query, k=100):
        scores = defaultdict(float)
        n = len(self.ids)
        for term in set(tokenize(query)):
            posting = self.postings.get(term, [])
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        top = sorted(scores, key=lambda i: (-scores[i], self.ids[i]))[:k]
        return [self.ids[i] for i in top]

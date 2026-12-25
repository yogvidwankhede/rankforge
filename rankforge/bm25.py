"""Okapi BM25 over an inverted index held in NumPy arrays."""
import math
import re
from collections import Counter, defaultdict

import numpy as np


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, docs, k1=0.9, b=0.4):
        # sorted ids make a stable sort on score break ties by id
        self.ids = sorted(docs)
        counts = [Counter(tokenize(docs[d])) for d in self.ids]
        lengths = np.array([sum(c.values()) for c in counts], np.float64)
        norm = k1 * (1 - b + b * lengths / (lengths.mean() or 1.0))
        postings = defaultdict(lambda: ([], []))
        for i, c in enumerate(counts):
            for term, tf in c.items():
                postings[term][0].append(i)
                postings[term][1].append(tf)
        n = len(self.ids)
        self.postings = {}
        for term, (rows, tfs) in postings.items():
            rows, tfs = np.array(rows, np.int32), np.array(tfs, np.float64)
            idf = math.log(1 + (n - rows.size + 0.5) / (rows.size + 0.5))
            self.postings[term] = rows, idf * tfs * (k1 + 1) / (tfs + norm[rows])

    def scored(self, query, k=100):
        """Top k (doc id, score) among documents that share a term with the query."""
        total = np.zeros(len(self.ids))
        for term in sorted(set(tokenize(query))):
            if term in self.postings:
                rows, weights = self.postings[term]
                total[rows] += weights
        matched = np.flatnonzero(total)
        if matched.size > k:
            cut = np.partition(total[matched], matched.size - k)[matched.size - k]
            matched = matched[total[matched] >= cut]
        top = matched[np.argsort(-total[matched], kind="stable")][:k]
        return [(self.ids[i], float(total[i])) for i in top]

    def search(self, query, k=100):
        return [d for d, _ in self.scored(query, k)]

"""Multinomial Naive Bayes written from scratch (no scikit-learn).
Works for English, Bangla and Banglish text."""
import math
import re
from collections import Counter

# a-z letters + the Bangla Unicode block
TOKEN_RE = re.compile(r"[a-z\u0980-\u09ff]+")


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)   # links
    text = re.sub(r"\d+", " numtoken ", text)                  # numbers (Bangla digits too)
    return " ".join(TOKEN_RE.findall(text))


class ScratchNaiveBayes:
    """P(class | words) ∝ P(class) * Π P(word | class), with Laplace smoothing."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, texts, labels):
        labels = list(labels)
        self.classes = sorted(set(labels))
        self.word_counts = {c: Counter() for c in self.classes}
        vocab = set()
        for text, y in zip(texts, labels):
            tokens = text.split()
            self.word_counts[y].update(tokens)
            vocab.update(tokens)
        self.vocab = vocab
        self.total_words = {c: sum(self.word_counts[c].values()) for c in self.classes}
        n = len(labels)
        counts = Counter(labels)
        self.log_prior = {c: math.log(counts[c] / n) for c in self.classes}
        return self

    def _log_likelihood(self, word, c):
        num = self.word_counts[c][word] + self.alpha
        den = self.total_words[c] + self.alpha * len(self.vocab)
        return math.log(num / den)

    def _scores(self, text):
        tokens = [w for w in text.split() if w in self.vocab]
        return {c: self.log_prior[c] + sum(self._log_likelihood(w, c) for w in tokens)
                for c in self.classes}

    def predict_proba_spam(self, text):
        s = self._scores(text)
        m = max(s.values())
        e = {c: math.exp(v - m) for c, v in s.items()}   # stable softmax
        return e[1] / sum(e.values())

    def predict(self, texts):
        return [1 if self.predict_proba_spam(t) >= 0.5 else 0 for t in texts]

    def explain(self, text, top=6):
        """Words in the message with their spam-vs-ham log-ratio (+ = spammy)."""
        words = {w for w in text.split() if w in self.vocab}
        out = [(w, self._log_likelihood(w, 1) - self._log_likelihood(w, 0)) for w in words]
        return sorted(out, key=lambda x: abs(x[1]), reverse=True)[:top]

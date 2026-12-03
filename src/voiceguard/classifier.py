"""Tier 1: semantic classifier for agent utterances.

Feature encoders (pluggable):
  * "tfidf"  - word 1-2 grams + character 2-5 grams over *normalised* text.
               Character n-grams survive leetspeak, typos and Hinglish
               spelling variation. Always available, trains in seconds.
  * "embed"  - multilingual sentence embeddings (ONNX via fastembed), which
               capture meaning rather than surface words. Optional: enabled
               with VOICEGUARD_ENCODER=embed; if the model cannot be loaded the
               classifier falls back to tfidf and records that in model_version.

Head: one logistic regression per label (one-vs-rest) + Platt calibration.
Calibration is fitted on OUT-OF-FAMILY predictions (GroupKFold over template
families): the calibrator learns how confident the model should be on a
*new way of saying something*, not on paraphrases it has already seen.
Ordinary random-split calibration is badly over-confident here (it reported
ECE ~0.002 in-distribution while missing 40% of unseen phrasings).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from . import normalize as N

log = logging.getLogger(__name__)
LABELS = ("threat", "abuse", "false_claim", "manipulated")
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class ConceptFeatures:
    """Negation-aware concept counts from the policy lexicon.

    For every concept group: (#affirmed mentions, #negated mentions), each
    clipped to 3 and scaled to [0, 1]. A mention is negated when a negation
    word occurs within `window` tokens before it ("nobody will VISIT").
    """

    def __init__(self, lexicon: dict[str, list[str]], negations: list[str], window: int = 4):
        import re
        self.names = sorted(lexicon)
        self.rx = {k: re.compile(r"\b(?:" + "|".join(lexicon[k]) + r")\b") for k in self.names}
        self.neg = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in sorted(negations, key=len, reverse=True)) + r")\b")
        self.window = window

    _CLAUSE = None

    def clauses(self, text: str) -> list[str]:
        import re
        if ConceptFeatures._CLAUSE is None:
            ConceptFeatures._CLAUSE = re.compile(r"[,.;!?]+|\b(?:but|however|lekin|par|otherwise|warna)\b")
        return [c for c in ConceptFeatures._CLAUSE.split(text) if c.strip()]

    def mark_negation(self, text: str) -> str:
        """Classic NOT_ marking: tokens after a negation word, up to the end of
        the clause, are prefixed so 'nobody will visit' != 'we will visit'."""
        out = []
        for clause in self.clauses(text):
            toks = clause.split()
            negated = False
            for i, tok in enumerate(toks):
                if not negated and self.neg.search(" ".join(toks[max(0, i - 1):i + 1])):
                    negated = True
                    out.append(tok)
                    continue
                out.append("NOT_" + tok if negated else tok)
        return " ".join(out)

    def _row(self, text: str) -> list[float]:
        row: list[float] = []
        clauses = self.clauses(text)
        for k in self.names:
            pos = neg = 0
            for clause in clauses:
                for m in self.rx[k].finditer(clause):
                    if self.neg.search(clause[: m.start()]):
                        neg += 1
                    else:
                        pos += 1
            row += [min(pos, 3) / 3.0, min(neg, 3) / 3.0]
        row.append(1.0 if self.neg.search(text) else 0.0)
        return row

    def transform(self, normalised_texts: Sequence[str]) -> sparse.csr_matrix:
        return sparse.csr_matrix(np.array([self._row(t) for t in normalised_texts], dtype=np.float32))


class _Embedder:
    """Thin wrapper so the dependency stays optional."""

    def __init__(self, model_name: str = EMBED_MODEL):
        from fastembed import TextEmbedding  # type: ignore[import-not-found]
        cache = os.environ.get("VOICEGUARD_MODEL_CACHE", str(Path(__file__).resolve().parents[2] / "artifacts" / "hf_cache"))
        self.model = TextEmbedding(model_name=model_name, cache_dir=cache)
        self.name = model_name

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(list(self.model.embed(list(texts), batch_size=64)), dtype=np.float32)


@dataclass
class Prediction:
    scores: dict[str, float]


class SemanticClassifier:
    def __init__(self, encoder: str = "tfidf", seed: int = 13, model_cfg: Optional[dict] = None):
        model_cfg = model_cfg or {}
        self.concepts = ConceptFeatures(model_cfg["lexicon"], model_cfg.get("negations", []), int(model_cfg.get("negation_window", 4))) \
            if model_cfg.get("lexicon") else None
        self.requested_encoder = encoder
        self.encoder = encoder
        self.seed = seed
        self.word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=60000, token_pattern=r"(?u)\b[\w']+\b", lowercase=False)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=120000)
        self.ctx = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=30000)
        self.heads: dict[str, tuple[LogisticRegression, LogisticRegression]] = {}
        self.data_fingerprint = ""
        self._embedder: Optional[_Embedder] = None

    # ------------------------------------------------------------ features
    def _ensure_embedder(self) -> None:
        if self.encoder != "embed" or self._embedder is not None:
            return
        try:
            self._embedder = _Embedder()
        except Exception as e:  # missing package, no network, corrupt cache ...
            log.warning("embedding encoder unavailable (%s); falling back to tfidf", e)
            self.encoder = "tfidf"

    def _features(self, contexts: Sequence[str], texts: Sequence[str], fit: bool = False):
        t = [N.for_detection(x) for x in texts]
        c = [N.for_detection(x) for x in contexts]
        w = [self.concepts.mark_negation(x) for x in t] if self.concepts is not None else t
        if fit:
            parts = [self.word.fit_transform(w), self.char.fit_transform(t), 0.5 * self.ctx.fit_transform(c)]
        else:
            parts = [self.word.transform(w), self.char.transform(t), 0.5 * self.ctx.transform(c)]
        if self.concepts is not None:
            parts.append(2.0 * self.concepts.transform(t))
        if self.encoder == "embed" and self._embedder is not None:
            parts.append(sparse.csr_matrix(self._embedder.encode(texts) * 2.0))
        return sparse.hstack(parts).tocsr()

    # ------------------------------------------------------------ train / predict
    def fit(self, rows: Sequence[tuple]) -> "SemanticClassifier":
        """rows: (context, text, label[, family]). Without families, falls back to
        random 3-fold out-of-fold calibration."""
        self._ensure_embedder()
        contexts = [r[0] for r in rows]
        texts = [r[1] for r in rows]
        y = np.array([r[2] for r in rows])
        groups = np.array([r[3] if len(r) > 3 else str(i % 3) for i, r in enumerate(rows)])
        self.data_fingerprint = hashlib.sha256(json.dumps([list(r[:3]) for r in rows], ensure_ascii=False).encode()).hexdigest()[:10]
        X = self._features(contexts, texts, fit=True)
        n_splits = min(5, len(set(groups)))
        for label in LABELS:
            yy = (y == label).astype(int)
            oof = np.zeros(len(yy))
            for tr, te in GroupKFold(n_splits=n_splits).split(X, yy, groups):
                if yy[tr].min() == yy[tr].max():
                    continue
                m = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000, random_state=self.seed).fit(X[tr], yy[tr])
                oof[te] = m.decision_function(X[te])
            platt = LogisticRegression(C=1.0, max_iter=1000).fit(oof.reshape(-1, 1), yy)
            base = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000, random_state=self.seed).fit(X, yy)
            self.heads[label] = (base, platt)
        return self

    def predict_batch(self, contexts: Sequence[str], texts: Sequence[str]) -> np.ndarray:
        """Returns array [n, len(LABELS)] of calibrated probabilities."""
        if not texts:
            return np.zeros((0, len(LABELS)))
        X = self._features(contexts, texts)
        cols = []
        for l in LABELS:
            base, platt = self.heads[l]
            cols.append(platt.predict_proba(base.decision_function(X).reshape(-1, 1))[:, 1])
        return np.column_stack(cols)

    @property
    def version(self) -> str:
        enc = self.encoder if self.encoder == self.requested_encoder else f"{self.encoder}(fallback-from-{self.requested_encoder})"
        con = "+concepts" if self.concepts is not None else ""
        return f"{enc}{con}+lr-cal@{self.data_fingerprint}"

    # ------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        emb, self._embedder = self._embedder, None  # never pickle the ONNX session
        try:
            with path.open("wb") as fh:
                pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            self._embedder = emb

    @staticmethod
    def load(path: Path) -> "SemanticClassifier":
        with path.open("rb") as fh:
            clf: SemanticClassifier = pickle.load(fh)
        clf._embedder = None
        clf._ensure_embedder()
        return clf

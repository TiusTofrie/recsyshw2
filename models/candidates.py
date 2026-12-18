from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from transformers import AutoModel, AutoTokenizer

from models.data import SEED


ENCODER = "cointegrated/rubert-tiny2"
PAIR_FEATURES = ["als", "co_likes", "char_tfidf", "candidate_likes", "candidate_views"]
ATTR_FEATURES = PAIR_FEATURES + ["relevance", "anchor_likes", "anchor_views"]


@dataclass
class Index:
    ids: np.ndarray
    positions: dict
    likes: np.ndarray
    views: np.ndarray
    texts: list
    positive: csr_matrix


def build_index(users, items, likes, views, texts):
    positions = {int(item): i for i, item in enumerate(items)}
    pairs = [
        (u, positions[item]) for u, user in enumerate(users)
        for item, rating in user.history.items() if rating == 1 and item in positions
    ]
    rows, cols = np.array(pairs).T
    matrix = csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(users), len(items)))
    return Index(
        items, positions, np.array([likes[item] for item in items]),
        np.array([views[item] for item in items]), texts, matrix,
    )


def encode_texts(texts, encoder_name=ENCODER, batch_size=128):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    model = AutoModel.from_pretrained(encoder_name).to(device).eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(
                texts[start : start + batch_size], padding=True, truncation=True,
                max_length=96, return_tensors="pt",
            ).to(device)
            vectors.append(model(**inputs).last_hidden_state[:, 0].cpu().numpy())
    normalized = normalize(np.vstack(vectors))
    normalized[np.array([not text for text in texts])] = 0
    return normalized


def build_pairs(index, encoder_name=ENCODER, neighbors=40, block=192):
    als = AlternatingLeastSquares(
        factors=48, regularization=0.15, alpha=20, iterations=18,
        random_state=SEED, num_threads=8, use_gpu=False,
    )
    als.fit(index.positive, show_progress=False)
    factors = normalize(als.item_factors)
    liked = normalize(index.positive.T.tocsr())
    word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=80000, sublinear_tf=True, dtype=np.float32,
    ).fit_transform(index.texts)
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 4), min_df=3,
        max_features=70000, sublinear_tf=True, dtype=np.float32,
    ).fit_transform(index.texts)
    neural = encode_texts(index.texts, encoder_name)
    chunks = []
    n = len(index.ids)
    for start in range(0, n, block):
        stop = min(start + block, n)
        anchors = np.arange(start, stop)
        signals = [
            factors[start:stop] @ factors.T,
            (liked[start:stop] @ liked.T).toarray(),
            (word[start:stop] @ word.T).toarray(),
            neural[start:stop] @ neural.T,
        ]
        for signal in signals:
            signal[np.arange(len(anchors)), anchors] = -np.inf
        choices = np.concatenate(
            [np.argpartition(signal, -neighbors, axis=1)[:, -neighbors:] for signal in signals],
            axis=1,
        )
        codes = np.unique((np.arange(len(anchors))[:, None] * n + choices).ravel())
        row, item = np.divmod(codes, n)
        anchor = anchors[row]
        collaborative, co_likes, lexical, semantic = (signal[row, item] for signal in signals)
        char_similarity = np.asarray(char[anchor].multiply(char[item]).sum(axis=1)).ravel()
        chunks.append(pd.DataFrame({
            "anchor": anchor, "candidate": item, "als": collaborative, "co_likes": co_likes,
            "word_tfidf": lexical, "semantic": semantic, "char_tfidf": char_similarity,
            "candidate_likes": np.log1p(index.likes[item]), "candidate_views": np.log1p(index.views[item]),
            "anchor_likes": np.log1p(index.likes[anchor]), "anchor_views": np.log1p(index.views[anchor]),
            "generator": np.maximum.reduce([
                np.maximum(collaborative, 0) * 0.8, co_likes, lexical,
                np.maximum(semantic - 0.45, 0) * 1.6,
            ]),
        }))
        if start % (block * 20) == 0:
            print(f"i2i: {stop}/{n}", flush=True)
    return pd.concat(chunks, ignore_index=True)

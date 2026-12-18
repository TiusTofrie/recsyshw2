from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker

from models.candidates import ATTR_FEATURES, PAIR_FEATURES
from models.data import SEED, ratings, user_key


M = 300
RANK_FEATURES = [
    "relevance", "attractiveness", "attr_mean", "generator",
    "support", "popularity", "exposure", "history_length", "user_like_rate",
]
CLASSIFIER_PARAMS = dict(
    iterations=240, depth=6, learning_rate=0.08, random_seed=SEED, thread_count=8,
    verbose=False, allow_writing_files=False,
)


def fit_relevance(pairs, index):
    has_text = np.array([bool(text) for text in index.texts])
    labeled = has_text[pairs["anchor"]] & has_text[pairs["candidate"]]
    pairs["weak_label"] = (pairs["word_tfidf"] >= 0.18) & (pairs["semantic"] >= 0.70)
    anchors = np.random.default_rng(SEED).permutation(len(index.ids)) % 5
    fold = anchors[pairs["anchor"]]
    train = labeled & (fold >= 2)
    validation = labeled & (fold == 1)
    evaluation = labeled & (fold == 0)
    model = CatBoostClassifier(**CLASSIFIER_PARAMS)
    model.fit(pairs.loc[train, PAIR_FEATURES], pairs.loc[train, "weak_label"].astype(int))
    pairs["relevance"] = model.predict_proba(pairs[PAIR_FEATURES])[:, 1]
    scores = pairs.loc[validation, "relevance"].to_numpy()
    labels = pairs.loc[validation, "weak_label"].to_numpy()
    thresholds = np.quantile(scores, [0.15, 0.25, 0.35, 0.40])
    threshold = max(thresholds, key=lambda cutoff: labels[scores >= cutoff].mean())
    kept = pairs["relevance"] >= threshold
    summary = pd.DataFrame([
        {
            "списки": name,
            "размеченных пар": int((evaluation & mask).sum()),
            "доля связанных": float(pairs.loc[evaluation & mask, "weak_label"].mean()),
            "средняя длина списка": float(mask.sum() / len(index.ids)),
        }
        for name, mask in (("До фильтра", np.ones(len(pairs), dtype=bool)), ("После фильтра", kept))
    ])
    return kept, threshold, summary


@dataclass
class Lists:
    offsets: np.ndarray
    ids: np.ndarray
    scores: np.ndarray

    @classmethod
    def from_pairs(cls, pairs, n):
        ordered = pairs.sort_values("anchor", kind="stable")
        anchors = ordered["anchor"].to_numpy()
        offsets = np.r_[0, np.bincount(anchors, minlength=n).cumsum()]
        return cls(
            offsets, ordered["candidate"].to_numpy(),
            ordered[["generator", "relevance", "attractiveness"]].to_numpy(dtype=np.float32),
        )

    def rows(self, anchor):
        return slice(self.offsets[anchor], self.offsets[anchor + 1])


def anchored_examples(users, pairs, index, split):
    ordered = pairs.sort_values("anchor", kind="stable")
    anchors = ordered["anchor"].to_numpy()
    item_indices = ordered["candidate"].to_numpy()
    offsets = np.r_[0, np.bincount(anchors, minlength=len(index.ids)).cumsum()]
    examples = []
    labels = []
    groups = []
    eligible_groups = 0
    for user in users:
        held = {
            index.positions[item]: label
            for item, label in getattr(user, split).items()
            if item in index.positions and label in (0, 1)
        }
        for anchor in user.anchors(index.positions):
            eligible_groups += 1
            row = index.positions[anchor]
            for idx in range(offsets[row], offsets[row + 1]):
                candidate = item_indices[idx]
                if candidate in held:
                    examples.append(idx)
                    labels.append(held[candidate])
                    groups.append(eligible_groups)
    result = ordered.iloc[examples][ATTR_FEATURES].reset_index(drop=True)
    result["label"] = labels
    result["group"] = groups
    return result, eligible_groups


def discounts(k):
    return 1 / np.log2(np.arange(2, k + 2))


def ndcg(hits, total_relevant, k=10):
    return float(np.asarray(hits[:k]) @ discounts(len(hits[:k])) / discounts(min(k, total_relevant)).sum())


def fit_attractiveness(users, pairs, index):
    fit_users = [user for user in users if user_key(user.uid, SEED + 1) % 5 != 0]
    rank_users = [user for user in users if user_key(user.uid, SEED + 1) % 5 == 0]
    fit, _ = anchored_examples(fit_users, pairs, index, "fit")
    model = CatBoostClassifier(**CLASSIFIER_PARAMS)
    model.fit(fit[ATTR_FEATURES], fit["label"])
    pairs["attractiveness"] = model.predict_proba(pairs[ATTR_FEATURES])[:, 1]
    evaluation, total_groups = anchored_examples(users, pairs, index, "validation")
    evaluation["attractiveness"] = model.predict_proba(evaluation[ATTR_FEATURES])[:, 1]
    values = []
    for _, group in evaluation.groupby("group", sort=False):
        labels = group["label"].to_numpy()
        n_positive = int(labels.sum())
        if len(labels) < 2 or n_positive == 0:
            continue
        values.append([
            ndcg(labels[np.argsort(-group[score].to_numpy(), kind="stable")], n_positive)
            for score in ("relevance", "attractiveness")
        ])
    summary = pd.DataFrame({
        "порядок": ["Релевантность", "Аттрактивность"],
        "NDCG@10": np.mean(values, axis=0),
        "групп в оценке": len(values),
        "исключено групп": total_groups - len(values),
    })
    return rank_users, summary, {"обучающих пар": len(fit), "пользователей для аттрактивности": len(fit_users),
                                 "пользователей для финального ранжирования": len(rank_users)}


def pool(user, lists, index, limit=M):
    known = {index.positions[item] for item in user.history if item in index.positions}
    rows = [lists.rows(index.positions[item]) for item in user.anchors(index.positions)]
    if not rows:
        return np.empty(0, dtype=int), np.empty((0, len(RANK_FEATURES)), dtype=np.float32)
    pairs = np.concatenate([lists.ids[row] for row in rows])
    scores = np.concatenate([lists.scores[row] for row in rows])
    ids, groups, counts = np.unique(pairs, return_inverse=True, return_counts=True)
    maximum = np.zeros((len(ids), 3), dtype=np.float32)
    np.maximum.at(maximum, groups, scores)
    mean_attr = np.bincount(groups, weights=scores[:, 2]) / counts
    gen, relevance, attractiveness = maximum.T
    ids_to_keep = np.flatnonzero(~np.isin(ids, np.fromiter(known, dtype=np.int64)))
    order = ids_to_keep[np.lexsort((ids[ids_to_keep], -gen[ids_to_keep]))[:limit]]
    ids = ids[order]
    length = len(user.history)
    scores = np.column_stack([
        relevance[order], attractiveness[order], mean_attr[order], gen[order],
        np.log1p(counts[order]), np.log1p(index.likes[ids]), np.log1p(index.views[ids]),
        np.full(len(ids), np.log1p(length)),
        np.full(len(ids), sum(rating == 1 for rating in user.history.values()) / length),
    ]).astype(np.float32)
    return ids, scores


def fit_ranker(users, lists, index):
    features, targets, groups = [], [], []
    for group, user in enumerate(users):
        ids, values = pool(user, lists, index)
        labels = np.array([user.fit.get(index.ids[item], -1) for item in ids])
        judged = (labels == 0) | (labels == 1)
        if np.unique(labels[judged]).size != 2:
            continue
        features.extend(values[judged])
        targets.extend(labels[judged])
        groups.extend([group] * judged.sum())
    model = CatBoostRanker(
        **{**CLASSIFIER_PARAMS, "iterations": 260},
        loss_function="YetiRank",
    )
    model.fit(features, targets, group_id=groups)
    return model, len(set(groups))


def rank_candidates(ids, features, ranker):
    if not len(ids):
        return ids, ids, ids
    relevance = np.argsort(-features[:, 0], kind="stable")[:10]
    attractiveness = np.argsort(-features[:, 1], kind="stable")[:10]
    final = np.argsort(-ranker.predict(features, thread_count=1), kind="stable")[:10]
    return ids[relevance], ids[attractiveness], ids[final]


def example_ranking(users, lists, index, ranker):
    for user in users:
        ids, features = pool(user, lists, index)
        if len(ids) < 10:
            continue
        rel, attr, final = rank_candidates(ids, features, ranker)
        if not np.array_equal(rel, attr):
            return pd.DataFrame(
                {"По релевантности": rel, "По аттрактивности": attr, "CatBoostRanker": final},
                index=pd.Index(range(1, 11), name="позиция"),
            )


def evaluate(users, raw, filtered, index, split, ranker=None, limit=M):
    methods = ["Популярность", "i2i: релевантность", "i2i: аттрактивность", "i2i: CatBoostRanker"]
    popularity = np.lexsort((index.ids, -index.likes))
    recall_m = []
    metrics = []
    audit = {
        "Пользователей в подвыборке": len(users), "Без опорного объекта": 0,
        "Без допустимых целей при наличии опоры": 0, "Пользователей в оценке": 0,
        "Положительных оценок": 0, "Целей вне каталога": 0, "Целей уже в истории": 0,
        "Целей у пользователей без опоры": 0, "Допустимых целей": 0,
    }
    for user in users:
        held = ratings(user.test) if split == "test" else getattr(user, split)
        positives = {item for item, label in held.items() if label == 1}
        in_catalog = positives & index.positions.keys()
        targets = {index.positions[item] for item in in_catalog - user.history.keys()}
        audit["Положительных оценок"] += len(positives)
        audit["Целей вне каталога"] += len(positives - in_catalog)
        audit["Целей уже в истории"] += len(in_catalog & user.history.keys())
        if not user.anchors(index.positions):
            audit["Без опорного объекта"] += 1
            audit["Целей у пользователей без опоры"] += len(targets)
            continue
        if not targets:
            audit["Без допустимых целей при наличии опоры"] += 1
            continue
        audit["Пользователей в оценке"] += 1
        audit["Допустимых целей"] += len(targets)
        raw_ids, _ = pool(user, raw, index, limit)
        ids, features = pool(user, filtered, index, limit)
        recall_m.append([len(targets.intersection(items)) / len(targets) for items in (raw_ids, ids)])
        if ranker is None:
            continue
        seen = {index.positions[item] for item in user.history if item in index.positions}
        popular = [item for item in popularity[: len(seen) + 10] if item not in seen][:10]
        rel, attr, final = rank_candidates(ids, features, ranker)
        metrics.append([
            [ndcg([item in targets for item in recs], len(targets)), len(targets.intersection(recs)) / len(targets)]
            for recs in (popular, rel, attr, final)
        ])
    table = (
        pd.DataFrame(np.mean(metrics, axis=0), index=methods, columns=["NDCG@10", "Recall@10"])
        if metrics else None
    )
    coverage = pd.DataFrame(
        {f"Recall@{limit}": np.mean(recall_m, axis=0)}, index=["До фильтра", "После фильтра"],
    )
    return table, coverage, pd.Series(audit, name="количество")

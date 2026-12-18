import csv
import gzip
import hashlib
import json
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlretrieve

import numpy as np


ARCHIVE_URL = "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
SEED = 42


@dataclass
class User:
    uid: int
    history: dict
    fit: dict
    validation: dict
    test: str

    def anchors(self, catalog):
        return [item for item, rating in self.history.items() if rating == 1 and item in catalog]


def prepare_files(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / name for name in ("user_ratings.gz", "item_meta.gz")]
    if not all(path.is_file() for path in paths):
        archive = directory / "zen_dataset.tar.gz"
        if not archive.exists():
            partial = archive.with_suffix(".partial")
            urlretrieve(ARCHIVE_URL, partial)
            partial.replace(archive)
        with tarfile.open(archive, "r|gz") as source:
            for member in source:
                target = directory / Path(member.name).name
                if target in paths and member.isfile() and not target.exists():
                    partial = target.with_suffix(".partial")
                    with source.extractfile(member) as stream, partial.open("wb") as output:
                        copyfileobj(stream, output)
                    partial.replace(target)
    return paths


def ratings(value):
    return {int(item): rating for item, rating in json.loads(value.replace("'", '"')).items()}


def user_key(uid, salt=SEED):
    return int.from_bytes(hashlib.blake2b(f"{salt}:{uid}".encode(), digest_size=8).digest(), "little")


def split_ratings(uid, observed):
    rng = np.random.default_rng(user_key(uid))
    parts = [{}, {}, {}]
    for label in sorted(set(observed.values())):
        items = sorted(item for item, rating in observed.items() if rating == label)
        rng.shuffle(items)
        n = len(items)
        first = (3 * n + 4) // 5
        second = first + (n - first + 1) // 2
        for part, batch in zip(parts, (items[:first], items[first:second], items[second:])):
            part.update(dict.fromkeys(batch, label))
    return parts


def summarize(n_users, n_items, counts):
    return {
        "пользователи": n_users, "объекты": n_items,
        "взаимодействия": sum(counts.values()), "оценка 0": counts[0], "оценка 1": counts[1],
        "другие оценки": sum(counts.values()) - counts[0] - counts[1],
    }


def load_users(path, max_users=16000):
    csv.field_size_limit(64 * 1024 * 1024)
    full_counts = Counter()
    full_items = set()
    n_users = 0
    selected = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            observed = ratings(row["trainRatings"])
            count = Counter(observed.values())
            full_items.update(observed)
            full_counts.update(count)
            n_users += 1
            if count[1] >= 5 and count[0] >= 5:
                uid = int(row["userId"])
                if user_key(uid) % 8 == 0:
                    selected.append((user_key(uid), uid, observed, row["testRatings"]))
    selected.sort(key=lambda row: row[0])
    users = []
    sample_counts = Counter()
    sample_items = set()
    for _, uid, observed, test in selected[:max_users]:
        sample_counts.update(observed.values())
        sample_items.update(observed)
        users.append(User(uid, *split_ratings(uid, observed), test))
    return users, {
        "Все trainRatings": summarize(n_users, len(full_items), full_counts),
        "Подвыборка trainRatings": summarize(len(users), len(sample_items), sample_counts),
    }


def history_catalog(users, catalog_size=16000, min_views=5):
    seen = Counter(item for user in users for item in user.history)
    likes = Counter(item for user in users for item, label in user.history.items() if label == 1)
    items = sorted(
        (item for item, count in seen.items() if count >= min_views and likes[item] >= 1),
        key=lambda item: (-seen[item], item),
    )[:catalog_size]
    return np.asarray(items, dtype=np.int64), likes, seen


def read_texts(path, catalog):
    wanted = set(catalog)
    result = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        print("Поля item_meta:", reader.fieldnames)
        id_field = next(name for name in reader.fieldnames if name.lower() in {"itemid", "item_id", "id"})
        text_fields = [
            name for name in reader.fieldnames
            if name.lower() in {"title", "content"}
        ]
        assert text_fields, reader.fieldnames
        for row in reader:
            item = int(row[id_field])
            if item in wanted:
                result[item] = " ".join(row[field].strip() for field in text_fields if row[field])[:600]
    return [result.get(item, "") for item in catalog]

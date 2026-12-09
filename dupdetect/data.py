"""Loading the TV data set and the gold standard."""
from __future__ import annotations

import itertools
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Sequence

import os

import numpy as np

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# data/ inside the project, or the course folder's data/ next to it
DATA_CANDIDATES = [os.path.join(_HERE, "data", "TVs-all-merged.json"),
                   os.path.join(_HERE, "..", "data", "TVs-all-merged.json")]


def default_data_path() -> str:
    for p in DATA_CANDIDATES:
        if os.path.exists(p):
            return os.path.normpath(p)
    raise FileNotFoundError("TVs-all-merged.json not found in " + " or ".join(DATA_CANDIDATES))


@dataclass(frozen=True)
class Product:
    """One offer. `model_id` is the gold label and is used only for evaluation."""
    idx: int
    shop: str
    title: str
    features: tuple[tuple[str, str], ...]   # key-value pairs from featuresMap, in file order
    model_id: str

    def with_text(self, title: str, features: tuple[tuple[str, str], ...]) -> "Product":
        return replace(self, title=title, features=features)


def load_products(path: str | None = None) -> list[Product]:
    """The outer JSON key is the model id; every offer under it is one product."""
    raw = json.load(open(path or default_data_path(), encoding="utf-8"))
    products = []
    for model_id, offers in raw.items():
        for offer in offers:
            products.append(Product(idx=len(products), shop=offer["shop"], title=offer["title"],
                                    features=tuple(offer["featuresMap"].items()), model_id=model_id))
    return products


def gold_pairs(products: Sequence[Product], subset: Sequence[int] | None = None) -> np.ndarray:
    """All unordered pairs (i < j) of products with the same model id, as global indices.
    Same-shop pairs are included (they count in the denominator of recall / PC)."""
    idx = range(len(products)) if subset is None else subset
    by_model = defaultdict(list)
    for i in idx:
        by_model[products[i].model_id].append(i)
    pairs = [(min(a, b), max(a, b)) for group in by_model.values() for a, b in itertools.combinations(group, 2)]
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def summary(products: Sequence[Product]) -> dict:
    gp = gold_pairs(products)
    shops = {p.shop for p in products}
    same = sum(products[a].shop == products[b].shop for a, b in gp)
    return dict(products=len(products), model_ids=len({p.model_id for p in products}),
                shops=len(shops), gold_pairs=len(gp), same_shop_gold_pairs=int(same))

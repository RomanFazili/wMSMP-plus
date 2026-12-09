"""Model words: the rows of the characteristic matrix that LSH works on.

A representation turns each product into a set of model words; `binary_matrix` turns these sets into the
sparse 0/1 characteristic matrix (products x model words). Two representations are used:

    title-mw   MSMP (SAC 2016): model words of the title only
    msmp+      MSMP+ (CAiSE 2018), also used by wMSMP+: title model words, title model words found in the
               values, and the decimal model words of the values

The cleaner (cleaning.py) is applied before, as part of the variant (experiment.Variant).
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from .data import Product

# ---------------------------------------------------------------- model-word definitions
# Title model words (van Bezu et al. 2015 / CAiSE 2018 Sect. 3.2)
TITLE_MW = re.compile(r'([a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*)')
# Key-value model words: decimal number with an optional alphabetic part (CAiSE 2018 Sect. 3.2)
VALUE_MW = re.compile(r'^\d+(\.\d+)?[a-zA-Z]+$|^\d+(\.\d+)?$')
_NUMERIC_PREFIX = re.compile(r'^\d+(\.\d+)?')


def title_model_words(text: str) -> set[str]:
    return {m.group(0) for m in TITLE_MW.finditer(text)}


def value_model_words(value: str) -> set[str]:
    """Decimal model words of a value, with the non-numeric part removed ('20.8lbs' -> '20.8')."""
    out = set()
    for tok in value.split():
        if VALUE_MW.match(tok):
            out.add(_NUMERIC_PREFIX.match(tok).group(0))
    return out


# ---------------------------------------------------------------- base class
class Representation(ABC):
    name: str = "abstract"

    def fit(self, products: Sequence[Product]) -> "Representation":
        """Learn anything that depends on the whole collection (e.g. a vocabulary). Default: nothing.
        Uses only the text of the products, never the model ids."""
        return self

    @abstractmethod
    def tokens(self, product: Product) -> set[str]:
        """The set of tokens (rows of the characteristic matrix) present in this product."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def binary_matrix(rep: Representation, products: Sequence[Product]) -> tuple[sp.csr_matrix, list[str]]:
    """Characteristic matrix: products x tokens, 1 if the product has the token."""
    rep.fit(products)
    token_sets = [rep.tokens(p) for p in products]
    vocab = sorted(set().union(*token_sets))
    col = {t: j for j, t in enumerate(vocab)}
    rows = np.repeat(np.arange(len(products)), [len(s) for s in token_sets])
    cols = np.fromiter((col[t] for s in token_sets for t in s), dtype=np.int64, count=len(rows))
    M = sp.csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(len(products), len(vocab)))
    return M, vocab


# ---------------------------------------------------------------- the two representations
class TitleModelWords(Representation):
    """MSMP (SAC 2016): model words of the title only."""
    name = "title-mw"

    def tokens(self, p: Product) -> set[str]:
        return title_model_words(p.title)


class MSMPPlus(Representation):
    """MSMP+ (CAiSE 2018 Algorithm 1): title model words, every title model word (from the vocabulary of all
    titles) that occurs in one of the product's values, and the decimal model words of the values."""
    name = "msmp+"

    def fit(self, products):
        self.title_vocab = set().union(*(title_model_words(p.title) for p in products))
        return self

    def tokens(self, p: Product) -> set[str]:
        found_in_values = set().union(*(title_model_words(v) for _, v in p.features)) if p.features else set()
        decimals = set().union(*(value_model_words(v) for _, v in p.features)) if p.features else set()
        return title_model_words(p.title) | (found_in_values & self.title_vocab) | decimals


REPRESENTATIONS: dict[str, type[Representation]] = {cls.name: cls for cls in (TitleModelWords, MSMPPlus)}

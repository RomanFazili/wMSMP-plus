"""Data cleaning (CAiSE 2018 Sect. 3.1, Table 1).

A `Cleaner` applies a list of string steps to the titles and to the attribute keys and values.

    none    no cleaning (MSMP, SAC 2016)
    units   lowercase, normalize inch / hz notations, glue the unit to its number (MSMP+, CAiSE 2018)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

from .data import Product

Step = Callable[[str], str]

# CAiSE 2018 Table 1: 'Inch', 'inches', '"', '-inch', ' inch', 'inch' -> 'inch'
#                     'Hertz', 'hertz', 'Hz', 'HZ', ' hz', '-hz', 'hz' -> 'hz'
_INCH_AFTER_NUMBER = re.compile(r'(?<=\d)[\s\-]*(?:inches|inch|"|”|\'\')(?![a-z])')
_INCH_WORD = re.compile(r'(?<![a-z])inches(?![a-z])')
_HZ_AFTER_NUMBER = re.compile(r'(?<=\d)[\s\-]*(?:hertz|hz)(?![a-z])')
_HZ_WORD = re.compile(r'(?<![a-z])hertz(?![a-z])')


def units(text: str) -> str:
    """'23 Inch' -> '23inch', '46"' -> '46inch', '120 Hz' -> '120hz' (also lowercases)."""
    t = text.lower()
    t = _INCH_AFTER_NUMBER.sub("inch", t)
    t = _INCH_WORD.sub("inch", t)
    t = _HZ_AFTER_NUMBER.sub("hz", t)
    return _HZ_WORD.sub("hz", t)


@dataclass(frozen=True)
class Cleaner:
    name: str
    title_steps: tuple[Step, ...] = ()
    attribute_steps: tuple[Step, ...] = ()

    def title(self, s: str) -> str:
        for step in self.title_steps:
            s = step(s)
        return s

    def attribute(self, s: str) -> str:
        for step in self.attribute_steps:
            s = step(s)
        return s

    @property
    def is_identity(self) -> bool:
        return not self.title_steps and not self.attribute_steps


CLEANERS: dict[str, Cleaner] = {"none": Cleaner("none"), "units": Cleaner("units", (units,), (units,))}


def clean_products(products: Sequence[Product], cleaner: Cleaner) -> list[Product]:
    if cleaner.is_identity:
        return list(products)
    return [p.with_text(cleaner.title(p.title),
                        tuple((cleaner.attribute(k), cleaner.attribute(v)) for k, v in p.features))
            for p in products]

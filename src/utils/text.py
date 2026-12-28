"""Polish text normalisation for lexical search."""

from __future__ import annotations

import re
from functools import lru_cache

import simplemma

_TOKEN = re.compile(r"[0-9]+[a-ząćęłńóśźż]*[⁰¹²³⁴⁵⁶⁷⁸⁹]*|[a-ząćęłńóśźżA-ZĄĆĘŁŃÓŚŹŻ]+")
_ASCII = str.maketrans("ąćęłńóśźż", "acelnoszz")

STOPWORDS = frozenset(
    """a aby albo ale ani bez bo być by był była było były byłem byłam będzie będą będę
    co coś czy dla do dziś dlaczego gdy gdzie go i ich ile ilu im in inny ja jak jaki jaka jakie jakich jakim
    jakiej jaką jakiego jest jestem jego jej je już kiedy kto kogo komu ktoś która które który których którym której
    lub ma mają mam mi mnie moja moje mój móc może można mogę mógł mogła musi muszę musieć na nad nam nas nie nich
    niż no o od oraz po pod podczas poza przed przez przy się są sobie swoje swoją swój ta tak tam te tego tej ten to
    trzeba tu tych tym u w we według wszystkie z za ze zrobić że został została zostać mieć ty my""".split()
)


@lru_cache(maxsize=400_000)
def _lemma(token: str) -> str:
    if token[0].isdigit():
        return token
    return simplemma.lemmatize(token, lang="pl").lower().translate(_ASCII)


def lemmatize(text: str) -> list[str]:
    """Lower-case, lemmatise and strip diacritics; stop words are removed."""
    tokens = (t.lower() for t in _TOKEN.findall(text))
    return [_lemma(t) for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]

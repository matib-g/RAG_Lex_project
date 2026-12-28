"""Prompts for the PLLuM model."""

SYSTEM_PROMPT = """Jesteś asystentem, który odpowiada na pytania o polskie prawo wyłącznie na podstawie podanych przepisów. Nie korzystasz z własnej wiedzy, nawet jeśli wydaje się nowsza lub pełniejsza."""

USER_TEMPLATE = """Przepisy:

{context}

Pytanie: {question}

Odpowiedz na pytanie według zasad:
- Pierwsze zdanie to konkretna odpowiedź na pytanie. Potem podaj najważniejsze warunki i wyjątki, razem najwyżej pięć zdań lub krótka lista.
- Liczby, kwoty, stawki i terminy przepisz dokładnie z przepisu.
- Na końcu każdego zdania podaj numer przepisu, z którego pochodzi, np. [1].
- Użyj tylko przepisów, które dotyczą pytania. O pozostałych nie wspominaj.
- Nie dodawaj przykładów, rad ani informacji, których nie ma w przepisach.
- Jeśli przepisy nie zawierają odpowiedzi, napisz tylko: Nie znalazłem odpowiedzi w dostępnych przepisach."""

CONDENSE_PROMPT = """Przekształć ostatnie pytanie użytkownika w samodzielne pytanie, zrozumiałe bez wcześniejszej rozmowy.
Nie odpowiadaj na nie. Jeśli pytanie jest już samodzielne, przepisz je bez zmian. Zwróć tylko jedno pytanie.

Wcześniejsze pytania:
{history}

Ostatnie pytanie: {question}

Samodzielne pytanie:"""

NO_ANSWER = "Nie znalazłem odpowiedzi w dostępnych przepisach."

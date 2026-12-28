from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000, description="Pytanie w języku naturalnym")
    top_k: int = Field(5, ge=1, le=10, description="Liczba przepisów przekazywanych modelowi")
    history: list[str] = Field(default_factory=list, max_length=20, description="Wcześniejsze pytania z rozmowy")

    @field_validator("query")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if len(value.strip()) < 3:
            raise ValueError("Pytanie jest za krótkie")
        return value.strip()


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(5, ge=1, le=20)


class Source(BaseModel):
    id: int
    act_id: str
    citation: str
    label: str
    act_title: str
    journal_ref: str
    amends: str
    section: str
    status: str
    in_force: bool
    status_note: str = Field(description="Ostrzeżenie o aktualności tekstu, puste gdy nie jest potrzebne")
    url: str
    text: str
    similarity: float
    cited: bool = False


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    from_cache: bool
    unsupported_numbers: list[str] = Field(description="Liczby z odpowiedzi, których nie ma w źródłach")
    timings: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    llm: str | None
    index: dict | None
    detail: str | None = None


class UpdateRequest(BaseModel):
    publisher: str = Field("DU", pattern="^(DU|MP)$")
    year: int = Field(2020, ge=1918, le=2100)
    limit: int = Field(10, ge=1, le=5000)


class UpdateResponse(BaseModel):
    status: str
    message: str

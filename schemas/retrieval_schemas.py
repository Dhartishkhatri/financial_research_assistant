
from datetime import date
from pydantic import BaseModel, ConfigDict, Field


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    content: str = Field(min_length=1)

    ticker: str
    cik: str
    form: str
    filing_date: date
    report_date: date | None = None

    accession_number: str
    source_url: str

    item_number: str
    section_title: str
    chunk_index: int

    similarity: float
    distance: float

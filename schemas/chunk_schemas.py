from datetime import date
from pydantic import BaseModel, ConfigDict, Field


class FilingChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str

    ticker: str
    cik: str
    form: str

    filing_date: date
    report_date: date | None = None

    accession_number: str
    source_url: str

    item_number: str
    section_title: str

    chunk_index: int = Field(ge=0)

    content: str = Field(min_length=1)

    character_count: int = Field(ge=1)
from datetime import date
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class FilingSection(BaseModel):
    """One identifiable section of an SEC filing."""

    model_config = ConfigDict(extra="forbid")

    item_number: str
    title: str
    content: str = Field(min_length=1)
    sequence: int = Field(ge=0)


class ParsedFiling(BaseModel):
    """Structured text extracted from an SEC filing."""

    model_config = ConfigDict(extra="forbid")

    ticker: str
    cik: str
    form: str
    filing_date: date
    report_date: Optional[date] = None
    accession_number: str
    source_url: str

    sections: list[FilingSection] = Field(default_factory=list)

    # Content outside recognized Item sections is retained too.
    full_text: str = ""
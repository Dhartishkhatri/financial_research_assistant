
# schemas/filing_schemas.py

from datetime import date
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class SECFiling(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    cik: str
    form: str
    filing_date: date
    report_date: Optional[date] = None
    accession_number: str
    primary_document: str

    filing_url: str
    local_path: Optional[str] = None

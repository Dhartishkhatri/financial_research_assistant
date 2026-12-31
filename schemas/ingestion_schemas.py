
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class IngestionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    accession_number: str
    form: str

    status: Literal["COMPLETED", "EMPTY"]

    total_chunks: int = Field(ge=0)
    embeddings_generated: int = Field(ge=0)
    chunks_stored: int = Field(ge=0)
    batches_processed: int = Field(ge=0)

    started_at: datetime
    completed_at: datetime

    @property
    def duration_seconds(self) -> float:
        return (
            self.completed_at - self.started_at
        ).total_seconds()

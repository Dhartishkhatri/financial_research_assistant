
from datetime import date
from pydantic import BaseModel, ConfigDict, Field


class EvidenceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    chunk_id: str

    ticker: str
    form: str
    filing_date: date
    accession_number: str

    item_number: str
    section_title: str
    source_url: str

    similarity: float


class RAGContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    context_text: str
    evidence: list[EvidenceReference] = Field(
        default_factory=list
    )
    total_evidence: int = Field(ge=0)

from pydantic import Field


class RAGAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    answer: str

    evidence: list[EvidenceReference] = Field(
        default_factory=list
    )

    cited_evidence_ids: list[str] = Field(
        default_factory=list
    )

    invalid_citation_ids: list[str] = Field(
        default_factory=list
    )

    citation_validation_passed: bool

    insufficient_evidence: bool = False
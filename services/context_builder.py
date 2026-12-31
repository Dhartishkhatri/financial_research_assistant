
from schemas.retrieval_schemas import RetrievedChunk
from schemas.rag_schemas import (
    EvidenceReference,
    RAGContext,
)


class ContextBuilderError(Exception):
    """Raised when evidence context cannot be constructed."""


class ContextBuilder:

    def __init__(self, max_context_chars: int = 18000):
        if (
            not isinstance(max_context_chars, int)
            or isinstance(max_context_chars, bool)
            or max_context_chars <= 0
        ):
            raise ValueError(
                "max_context_chars must be a positive integer."
            )

        self.max_context_chars = max_context_chars

    def build(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> RAGContext:

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(chunks, list):
            raise ValueError("Chunks must be a list.")

        context_parts = []
        evidence_references = []
        current_length = 0

        for index, chunk in enumerate(chunks, start=1):

            evidence_id = f"E{index}"

            evidence_text = (
                f"[{evidence_id}]\n"
                f"Ticker: {chunk.ticker}\n"
                f"Filing: {chunk.form}\n"
                f"Filing date: {chunk.filing_date}\n"
                f"Item: {chunk.item_number} - "
                f"{chunk.section_title}\n"
                f"Accession: {chunk.accession_number}\n"
                f"Content:\n{chunk.content.strip()}"
            )

            separator = "\n\n"

            additional_length = (
                len(evidence_text)
                + (len(separator) if context_parts else 0)
            )

            if current_length + additional_length > self.max_context_chars:
                break

            context_parts.append(evidence_text)
            current_length += additional_length

            evidence_references.append(
                EvidenceReference(
                    evidence_id=evidence_id,
                    chunk_id=chunk.chunk_id,
                    ticker=chunk.ticker,
                    form=chunk.form,
                    filing_date=chunk.filing_date,
                    accession_number=chunk.accession_number,
                    item_number=chunk.item_number,
                    section_title=chunk.section_title,
                    source_url=chunk.source_url,
                    similarity=chunk.similarity,
                )
            )

        return RAGContext(
            question=question.strip(),
            context_text="\n\n".join(context_parts),
            evidence=evidence_references,
            total_evidence=len(evidence_references),
        )

import logging
import re

from langchain_core.messages import BaseMessage

from services.retrieval_service import RetrievalService
from services.context_builder import ContextBuilder
from prompts.rag_prompts import rag_prompt

from schemas.rag_schemas import RAGAnswer


logger = logging.getLogger(__name__)


class RAGServiceError(Exception):
    """Raised when RAG answer generation fails."""


class RAGService:

    CITATION_PATTERN = CITATION_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:\[(E\d+)\]|\*(E\d+)\*|`(E\d+)`)",
    re.IGNORECASE,
)

    INSUFFICIENT_EVIDENCE_MESSAGE = (
        "Insufficient evidence in the retrieved SEC filing passages "
        "to answer this question reliably."
    )

    def __init__(
        self,
        retrieval_service: RetrievalService,
        context_builder: ContextBuilder,
        llm,
    ):
        self.retrieval_service = retrieval_service
        self.context_builder = context_builder
        self.llm = llm

    def _extract_answer(self, response) -> str:
        """Extract text from a LangChain model response."""

        if isinstance(response, BaseMessage):
            content = response.content
        else:
            content = response

        if not isinstance(content, str):
            raise RAGServiceError(
                "LLM returned an unsupported response format."
            )

        answer = content.strip()

        if not answer:
            raise RAGServiceError(
                "LLM returned an empty answer."
            )

        return answer

    def _extract_citations(self, answer: str) -> list[str]:
        """Extract unique citation IDs in their original order."""

        citations = []

        for match in self.CITATION_PATTERN.finditer(answer):
            evidence_id = next(
                group
                for group in match.groups()
                if group is not None
            )

            citations.append(evidence_id.upper())

        return list(dict.fromkeys(citations))

    def _validate_citations(
        self,
        cited_ids: list[str],
        available_ids: set[str],
    ) -> list[str]:
        """Return citations that do not exist in retrieved evidence."""

        return [
            evidence_id
            for evidence_id in cited_ids
            if evidence_id not in available_ids
        ]

    def answer_question(
        self,
        question: str,
        ticker: str,
        top_k: int = 5,
        form: str | None = None,
        item_number: str | None = None,
    ) -> RAGAnswer:

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Ticker cannot be empty.")

        try:
            # Step 1: Retrieve relevant SEC filing chunks.
            retrieved_chunks = self.retrieval_service.retrieve(
                query=question,
                ticker=ticker,
                top_k=top_k,
                form=form,
                item_number=item_number,
            )
            print("\n" + "=" * 60)
            print("RETRIEVED EVIDENCE CONTENT")
            print("=" * 60)

            for index, chunk in enumerate(retrieved_chunks, start=1):
                print(f"\nEvidence ID: E{index}")
                print(f"Ticker: {chunk.ticker}")
                print(f"Form: {chunk.form}")
                print(f"Section: {chunk.section_title}")
                print(f"Item: {chunk.item_number}")
                print(f"Similarity: {chunk.similarity:.4f}")
                print("\nContent:")
                print(chunk.content)
                print("-" * 60)
            # Step 2: Build the evidence context.
            rag_context = self.context_builder.build(
                question=question,
                chunks=retrieved_chunks,
            )

            # Step 3: Handle empty evidence without calling the LLM.
            if rag_context.total_evidence == 0:
                return RAGAnswer(
                    question=question.strip(),
                    answer=self.INSUFFICIENT_EVIDENCE_MESSAGE,
                    evidence=[],
                    cited_evidence_ids=[],
                    invalid_citation_ids=[],
                    citation_validation_passed=True,
                    insufficient_evidence=True,
                )

            # Step 4: Format the prompt.
            prompt_value = rag_prompt.invoke(
                {
                    "question": rag_context.question,
                    "context_text": rag_context.context_text,
                }
            )

            # Step 5: Generate the answer.
            response = self.llm.invoke(prompt_value)

            answer_text = self._extract_answer(response)

            # Step 6: Extract and validate citations.
            cited_ids = self._extract_citations(answer_text)

            available_ids = {
                evidence.evidence_id
                for evidence in rag_context.evidence
            }

            invalid_ids = self._validate_citations(
                cited_ids=cited_ids,
                available_ids=available_ids,
            )

            # Step 7: Construct the structured response.
            return RAGAnswer(
                question=rag_context.question,
                answer=answer_text,
                evidence=rag_context.evidence,
                cited_evidence_ids=cited_ids,
                invalid_citation_ids=invalid_ids,
                citation_validation_passed=(len(cited_ids) > 0 and len(invalid_ids) == 0),
                insufficient_evidence=False,
            )

        except RAGServiceError:
            raise

        except Exception as exc:
            logger.exception(
                "RAG answer generation failed for ticker %s",
                ticker,
            )

            raise RAGServiceError(
                f"Unable to generate RAG answer: {exc}"
            ) from exc
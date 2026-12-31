import hashlib
import re

from schemas.chunk_schemas import FilingChunk
from schemas.parsed_filing_schemas import ParsedFiling


class FilingChunker:

    def __init__(
        self,
        chunk_size: int = 4000,
        chunk_overlap: int = 400,
        min_chunk_size: int = 200,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size."
            )

        if min_chunk_size <= 0 or min_chunk_size > chunk_size:
            raise ValueError("Invalid min_chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    @staticmethod
    def _generate_chunk_id(
        accession_number: str,
        item_number: str,
        chunk_index: int,
        content: str,
    ) -> str:
        """
        Generate a deterministic ID for a filing chunk.

        The same filing section and content will always
        produce the same ID.
        """
        raw_id = (
            f"{accession_number}|"
            f"{item_number}|"
            f"{chunk_index}|"
            f"{content}"
        )

        return hashlib.sha256(
            raw_id.encode("utf-8")
        ).hexdigest()
    
    @staticmethod
    def _split_long_text(text: str, max_size: int) -> list[str]:
        """Split an oversized paragraph or table line."""

        parts = []

        while len(text) > max_size:
            split_position = text.rfind(" ", 0, max_size)

            if split_position <= 0:
                split_position = max_size

            parts.append(text[:split_position].strip())
            text = text[split_position:].strip()

        if text:
            parts.append(text)

        return parts

    def _build_units(self, content: str) -> list[str]:
        """
        Convert section content into manageable units.

        Paragraph boundaries are preferred. Oversized paragraphs
        are split by lines and then by characters if necessary.
        """
        paragraphs = re.split(r"\n\s*\n", content.strip())

        units = []

        for paragraph in paragraphs:
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            if len(paragraph) <= self.chunk_size:
                units.append(paragraph)
                continue

            # Large blocks often contain financial tables.
            # Split by rows to preserve row relationships.
            lines = paragraph.splitlines()

            if len(lines) > 1:
                for line in lines:
                    line = line.strip()

                    if not line:
                        continue

                    if len(line) <= self.chunk_size:
                        units.append(line)
                    else:
                        units.extend(
                            self._split_long_text(
                                line,
                                self.chunk_size,
                            )
                        )
            else:
                units.extend(
                    self._split_long_text(
                        paragraph,
                        self.chunk_size,
                    )
                )

        return units

    
   
    def _create_text_chunks(self, content: str) -> list[str]:
        units = self._build_units(content)

        chunks = []
        current_text = ""

        for unit in units:
            if not unit.strip():
                continue

            # Defensive handling: every unit must fit independently.
            if len(unit) > self.chunk_size:
                raise ValueError(
                    "Internal chunking error: unit exceeds chunk_size."
                )

            candidate = (
                f"{current_text}\n\n{unit}"
                if current_text else unit
            )

            if len(candidate) <= self.chunk_size:
                current_text = candidate
                continue

            # Save the completed chunk.
            if current_text:
                chunks.append(current_text)

            # Carry trailing context into the next chunk.
            overlap_text = current_text[-self.chunk_overlap:]

            # Avoid starting overlap in the middle of a word.
            if overlap_text:
                first_space = overlap_text.find(" ")
                if first_space != -1:
                    overlap_text = overlap_text[first_space + 1:]

            # Ensure overlap plus the next unit fits.
            available_overlap = (
                self.chunk_size - len(unit) - 2
            )

            if available_overlap <= 0:
                overlap_text = ""
            elif len(overlap_text) > available_overlap:
                overlap_text = overlap_text[-available_overlap:]

            if overlap_text:
                current_text = f"{overlap_text}\n\n{unit}"
            else:
                current_text = unit

            # Final safety check.
            if len(current_text) > self.chunk_size:
                raise ValueError(
                    "Generated chunk exceeds configured chunk_size."
                )

        if current_text:
            chunks.append(current_text)

        return [
            chunk for chunk in chunks
            if chunk.strip()
        ]

    def chunk_filing(
        self,
        filing: ParsedFiling,
    ) -> list[FilingChunk]:

        all_chunks = []

        for section in filing.sections:

            text_chunks = self._create_text_chunks(
                section.content
            )

            for index, content in enumerate(text_chunks):

                chunk_id = self._generate_chunk_id(
                    filing.accession_number,
                    section.item_number,
                    index,
                    content,
                )

                all_chunks.append(
                    FilingChunk(
                        chunk_id=chunk_id,
                        ticker=filing.ticker,
                        cik=filing.cik,
                        form=filing.form,
                        filing_date=filing.filing_date,
                        report_date=filing.report_date,
                        accession_number=filing.accession_number,
                        source_url=filing.source_url,
                        item_number=section.item_number,
                        section_title=section.title,
                        chunk_index=index,
                        content=content,
                        character_count=len(content),
                    )
                )

        return all_chunks
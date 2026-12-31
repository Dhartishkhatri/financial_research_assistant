
import logging
import re
from pathlib import Path

from bs4 import BeautifulSoup

from schemas.parsed_filing_schemas import (
    FilingSection,
    ParsedFiling,
)


logger = logging.getLogger(__name__)


class SECFilingParserError(Exception):
    """Raised when an SEC filing cannot be parsed."""


class SECFilingParser:
    """
    Parses SEC 10-K and 10-Q HTML filings.

    Responsibilities:
    1. Read downloaded HTML filings.
    2. Remove scripts, styles and irrelevant markup.
    3. Extract paragraphs, headings, lists and tables.
    4. Identify SEC Item sections.
    5. Remove duplicate TOC sections.
    6. Return structured filing content.
    """

    ITEM_PATTERN = re.compile(
        r"^\s*ITEM\s+(\d+[A-Z]?)\.?\s*(.*?)\s*$",
        flags=re.IGNORECASE,
    )

    REMOVE_TAGS = [
        "script",
        "style",
        "noscript",
        "ix:header",
        "ix:hidden",
    ]

    def parse_filing(self, filing) -> ParsedFiling:
        """
        Parse an SECFiling object into a ParsedFiling object.

        The SECFiling object must contain a valid local_path.
        """

        if not filing.local_path:
            raise SECFilingParserError(
                "Filing has no local_path. Download it first."
            )

        file_path = Path(filing.local_path)

        if not file_path.exists():
            raise SECFilingParserError(
                f"Filing file does not exist: {file_path}"
            )

        if not file_path.is_file():
            raise SECFilingParserError(
                f"Filing path is not a file: {file_path}"
            )

        try:
            html = file_path.read_text(
                encoding="utf-8",
                errors="replace",
            )

        except OSError as exc:
            raise SECFilingParserError(
                f"Unable to read filing: {file_path}"
            ) from exc

        if not html.strip():
            raise SECFilingParserError(
                "Filing HTML is empty."
            )

        try:
            soup = BeautifulSoup(html, "html.parser")

        except Exception as exc:
            raise SECFilingParserError(
                "Unable to parse SEC filing HTML."
            ) from exc

        # Remove non-content elements.
        for tag in soup.find_all(self.REMOVE_TAGS):
            tag.decompose()

        body = soup.body or soup

        # Extract readable content.
        blocks = self._extract_blocks(body)

        if not blocks:
            raise SECFilingParserError(
                "No readable content was extracted from the filing."
            )

        full_text = "\n\n".join(blocks)

        # Identify and extract Item sections.
        sections = self._build_sections(blocks)

        logger.info(
            "Parsed filing %s: %d blocks, %d sections",
            filing.accession_number,
            len(blocks),
            len(sections),
        )

        return ParsedFiling(
            ticker=filing.ticker,
            cik=filing.cik,
            form=filing.form,
            filing_date=filing.filing_date,
            report_date=filing.report_date,
            accession_number=filing.accession_number,
            source_url=filing.filing_url,
            sections=sections,
            full_text=full_text,
        )

    def _extract_blocks(self, body) -> list[str]:
        """
        Extract readable HTML blocks.

        Financial tables are converted into row-based text
        instead of being discarded.
        """

        blocks = []

        tags = body.find_all(
            [
                "p",
                "table",
                "li",
                "h1",
                "h2",
                "h3",
                "h4",
                "h5",
                "h6",
                "div",
            ]
        )

        for tag in tags:

            # Avoid extracting parent divs when their nested
            # content is already represented by child elements.
            if tag.name == "div":

                has_nested_block = tag.find(
                    [
                        "p",
                        "table",
                        "li",
                        "h1",
                        "h2",
                        "h3",
                        "h4",
                        "h5",
                        "h6",
                        "div",
                    ]
                )

                if has_nested_block:
                    continue

            if tag.name == "table":
                text = self._extract_table(tag)

            else:
                text = tag.get_text(" ", strip=True)

            text = self._clean_text(text)

            if text and (
                not blocks or blocks[-1] != text
            ):
                blocks.append(text)

        return blocks

    @staticmethod
    def _extract_table(table) -> str:
        """
        Convert HTML tables into readable text.

        Example:

        Metric | 2026 | 2025 | 2024
        Revenue | 100 | 90 | 80

        This preserves relationships between financial
        metric labels and their corresponding values.
        """

        rows = []

        for tr in table.find_all("tr"):

            cells = tr.find_all(["th", "td"])

            values = [
                cell.get_text(" ", strip=True)
                for cell in cells
            ]

            values = [
                re.sub(r"\s+", " ", value).strip()
                for value in values
            ]

            if any(values):
                rows.append(" | ".join(values))

        return "\n".join(rows)

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Normalize extracted text and remove SEC page headers.

        Does not remove financial table headers or units.
        """

        text = text.replace("\xa0", " ")

        cleaned_lines = []

        page_header_pattern = (
            r"^.+?\s+\|\s+\d{4}\s+Form\s+"
            r"(?:10-K|10-Q)\s+\|\s+\d+\s*$"
        )

        for line in text.splitlines():

            line = re.sub(
                r"[ \t]+",
                " ",
                line,
            ).strip()

            if not line:
                continue

            # Example:
            # Apple Inc. | 2026 Form 10-K | 6
            if re.match(
                page_header_pattern,
                line,
                flags=re.IGNORECASE,
            ):
                continue

            cleaned_lines.append(line)

        return "\n".join(cleaned_lines).strip()

    def _build_sections(
        self,
        blocks: list[str],
    ) -> list[FilingSection]:
        """
        Group extracted blocks under SEC Item headings.

        SEC filings frequently contain a table of contents
        that repeats Item headings.

        When an Item appears more than once, retain the
        occurrence with the longest content.
        """

        sections = []

        current_item = None
        current_title = ""
        current_content = []

        def save_current_section():

            if current_item is None:
                return

            content = "\n\n".join(
                current_content
            ).strip()

            if content:

                sections.append(
                    FilingSection(
                        item_number=current_item,
                        title=(
                            current_title
                            or f"Item {current_item}"
                        ),
                        content=content,
                        sequence=len(sections),
                    )
                )

        for block in blocks:

            match = self.ITEM_PATTERN.match(block)

            if match:

                save_current_section()

                current_item = match.group(1).upper()

                heading_text = match.group(2).strip()

                current_title = (
                    heading_text.strip(" .:-")
                    or f"Item {current_item}"
                )

                current_content = [block]

                continue

            if current_item is not None:
                current_content.append(block)

        # Save the final section.
        save_current_section()

        # Deduplicate sections.
        best_sections = {}

        for section in sections:

            existing = best_sections.get(
                section.item_number
            )

            if (
                existing is None
                or len(section.content) > len(existing.content)
            ):
                best_sections[section.item_number] = section

        # Restore original document order.
        deduplicated_sections = sorted(
            best_sections.values(),
            key=lambda section: section.sequence,
        )

        # Reassign continuous sequence numbers.
        return [
            section.model_copy(
                update={"sequence": index}
            )
            for index, section in enumerate(
                deduplicated_sections
            )
        ]

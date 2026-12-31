from datetime import date
from pathlib import Path

import pytest
from ingestion.filing_parser import SECFilingParser
from ingestion.filing_chunker import FilingChunker
from schemas.filing_schemas import SECFiling
from ingestion.sec_filing_parser import (
    SECFilingParser,
    SECFilingParserError,
)


@pytest.fixture
def parser():
    return SECFilingParser()


@pytest.fixture
def sample_filing(tmp_path):
    html = """
    <html>
      <head>
        <title>Example 10-K</title>
        <script>var unwanted = "remove me";</script>
        <style>.hidden { display: none; }</style>
      </head>
      <body>
        <h1>Annual Report</h1>

        <div>ITEM 1. BUSINESS</div>
        <p>We develop and sell technology products.</p>
        <p>Our business operates globally.</p>

        <div>ITEM 1A. RISK FACTORS</div>
        <p>We face competition and supply chain risks.</p>

        <div>ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS</div>
        <p>Revenue increased during the fiscal year.</p>

        <table>
          <tr><th>Metric</th><th>2024</th><th>2023</th></tr>
          <tr><td>Revenue</td><td>100</td><td>90</td></tr>
        </table>
      </body>
    </html>
    """

    file_path = tmp_path / "sample_10k.htm"
    file_path.write_text(html, encoding="utf-8")

    return SECFiling(
        ticker="TEST",
        cik="0000000001",
        form="10-K",
        filing_date=date(2025, 2, 15),
        report_date=date(2024, 12, 31),
        accession_number="0000000001-25-000001",
        primary_document="sample_10k.htm",
        filing_url="https://www.sec.gov/example",
        local_path=str(file_path),
    )


def test_parse_filing_extracts_metadata(parser, sample_filing):
    result = parser.parse_filing(sample_filing)

    assert result.ticker == "TEST"
    assert result.form == "10-K"
    assert result.filing_date == date(2025, 2, 15)
    assert result.accession_number == sample_filing.accession_number


def test_parse_filing_extracts_item_sections(parser, sample_filing):
    result = parser.parse_filing(sample_filing)

    item_numbers = [
        section.item_number for section in result.sections
    ]

    assert item_numbers == ["1", "1A", "7"]


def test_parse_filing_preserves_section_content(parser, sample_filing):
    result = parser.parse_filing(sample_filing)

    business_section = result.sections[0]

    assert "technology products" in business_section.content
    assert "operates globally" in business_section.content


def test_parse_filing_preserves_financial_tables(parser, sample_filing):
    result = parser.parse_filing(sample_filing)

    assert "Revenue | 100 | 90" in result.full_text


def test_parse_filing_removes_scripts_and_styles(parser, sample_filing):
    result = parser.parse_filing(sample_filing)

    assert "unwanted" not in result.full_text
    assert ".hidden" not in result.full_text


def test_parse_filing_rejects_missing_local_path(parser):
    filing = SECFiling(
        ticker="TEST",
        cik="0000000001",
        form="10-K",
        filing_date=date(2025, 2, 15),
        accession_number="0000000001-25-000001",
        primary_document="sample.htm",
        filing_url="https://www.sec.gov/example",
    )

    with pytest.raises(SECFilingParserError):
        parser.parse_filing(filing)


def test_parse_filing_rejects_nonexistent_file(parser, tmp_path):
    filing = SECFiling(
        ticker="TEST",
        cik="0000000001",
        form="10-K",
        filing_date=date(2025, 2, 15),
        accession_number="0000000001-25-000001",
        primary_document="missing.htm",
        filing_url="https://www.sec.gov/example",
        local_path=str(tmp_path / "missing.htm"),
    )

    with pytest.raises(SECFilingParserError):
        parser.parse_filing(filing)


def test_parse_filing_rejects_empty_html(parser, sample_filing):
    Path(sample_filing.local_path).write_text("", encoding="utf-8")

    with pytest.raises(SECFilingParserError):
        parser.parse_filing(sample_filing)



def test_clean_text_removes_sec_page_headers(parser):
    text = """
    Apple Inc. | 2026 Form 10-K | 6
    Revenue increased during the year.
    """

    cleaned = parser._clean_text(text)

    assert "Apple Inc." not in cleaned
    assert "Revenue increased" in cleaned
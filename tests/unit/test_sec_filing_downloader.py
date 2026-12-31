
# tests/unit/test_sec_filing_downloader.py

from datetime import date
from unittest.mock import Mock

import pytest
import requests

from ingestion.sec_filing_downloader import (
    SECFilingDownloader,
    SECFilingDownloaderError,
)
from schemas.filing_schemas import SECFiling


class FakeResponse:

    def __init__(self, payload=None, content=b""):
        self.payload = payload
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


@pytest.fixture
def sec_provider():
    provider = Mock()
    provider.get_company_cik.return_value = "0000320193"
    return provider


@pytest.fixture
def submissions_payload():
    return {
        "filings": {
            "recent": {
                "form": ["10-K", "10-Q", "8-K"],
                "accessionNumber": [
                    "0000320193-24-000001",
                    "0000320193-24-000002",
                    "0000320193-24-000003",
                ],
                "filingDate": [
                    "2024-11-01",
                    "2025-02-01",
                    "2025-02-05",
                ],
                "reportDate": [
                    "2024-09-28",
                    "2024-12-28",
                    "2025-02-05",
                ],
                "primaryDocument": [
                    "aapl-20240928.htm",
                    "aapl-20241228.htm",
                    "aapl-8k.htm",
                ],
            }
        }
    }


@pytest.fixture
def mock_session(submissions_payload):
    session = Mock()
    session.headers = {}

    session.get.return_value = FakeResponse(
        payload=submissions_payload
    )

    return session


@pytest.fixture
def downloader(sec_provider, mock_session, tmp_path):
    return SECFilingDownloader(
        sec_provider=sec_provider,
        user_agent="ResearchPlatform test@example.com",
        output_dir=str(tmp_path),
        session=mock_session,
    )


def test_get_company_filings_returns_10k_and_10q(downloader):

    filings = downloader.get_company_filings(
        ticker="aapl",
        limit=10,
    )

    assert len(filings) == 2

    assert filings[0].ticker == "AAPL"
    assert filings[0].form == "10-Q"
    assert filings[1].form == "10-K"


def test_get_company_filings_filters_by_form(downloader):

    filings = downloader.get_company_filings(
        ticker="AAPL",
        forms=["10-K"],
    )

    assert len(filings) == 1
    assert filings[0].form == "10-K"


def test_constructs_correct_filing_url(downloader):

    filings = downloader.get_company_filings(
        ticker="AAPL",
        forms=["10-K"],
    )

    expected_url = (
        "https://www.sec.gov/Archives/edgar/data/"
        "320193/"
        "000032019324000001/"
        "aapl-20240928.htm"
    )

    assert filings[0].filing_url == expected_url


def test_filing_metadata_is_parsed_correctly(downloader):

    filings = downloader.get_company_filings(
        ticker="AAPL",
        forms=["10-K"],
    )

    filing = filings[0]

    assert filing.cik == "0000320193"
    assert filing.accession_number == "0000320193-24-000001"
    assert filing.filing_date == date(2024, 11, 1)
    assert filing.report_date == date(2024, 9, 28)


def test_download_filing_saves_document(
    downloader,
    mock_session,
):

    mock_session.get.return_value = FakeResponse(
        content=b"<html>Apple annual report</html>"
    )

    filing = SECFiling(
        ticker="AAPL",
        cik="0000320193",
        form="10-K",
        filing_date=date(2024, 11, 1),
        report_date=date(2024, 9, 28),
        accession_number="0000320193-24-000001",
        primary_document="aapl-20240928.htm",
        filing_url="https://www.sec.gov/example.htm",
    )

    downloaded = downloader.download_filing(filing)

    assert downloaded.local_path is not None

    with open(downloaded.local_path, "rb") as file:
        assert file.read() == b"<html>Apple annual report</html>"


def test_download_filing_skips_existing_file(
    downloader,
    mock_session,
):

    filing = SECFiling(
        ticker="AAPL",
        cik="0000320193",
        form="10-K",
        filing_date=date(2024, 11, 1),
        report_date=date(2024, 9, 28),
        accession_number="0000320193-24-000001",
        primary_document="aapl-20240928.htm",
        filing_url="https://www.sec.gov/example.htm",
    )

    destination = (
        downloader.output_dir
        / "AAPL"
        / filing.accession_number
    )

    destination.mkdir(parents=True)
    existing_file = destination / filing.primary_document
    existing_file.write_bytes(b"already downloaded")

    downloaded = downloader.download_filing(filing)

    assert downloaded.local_path == str(existing_file)
    mock_session.get.assert_not_called()


def test_rejects_invalid_primary_document(downloader):

    with pytest.raises(SECFilingDownloaderError):
        downloader._validate_primary_document(
            "../../malicious.html"
        )


def test_rejects_unsupported_filing_form(downloader):

    with pytest.raises(ValueError):
        downloader.get_company_filings(
            ticker="AAPL",
            forms=["8-K"],
        )


def test_rejects_empty_ticker(downloader):

    with pytest.raises(ValueError):
        downloader.get_company_filings(
            ticker=" ",
        )


def test_rejects_non_positive_limit(downloader):

    with pytest.raises(ValueError):
        downloader.get_company_filings(
            ticker="AAPL",
            limit=0,
        )

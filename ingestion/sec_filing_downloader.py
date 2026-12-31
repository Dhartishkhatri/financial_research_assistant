
# ingestion/sec_filing_downloader.py

import logging
import re
from pathlib import Path
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from schemas.filing_schemas import SECFiling


logger = logging.getLogger(__name__)


class SECFilingDownloaderError(Exception):
    """Base exception for SEC filing downloader errors."""


class FilingNotFoundError(SECFilingDownloaderError):
    """Raised when no matching filing is available."""


class SECFilingDownloader:

    SUBMISSIONS_URL = (
        "https://data.sec.gov/submissions/CIK{}.json"
    )

    ARCHIVES_BASE_URL = (
        "https://www.sec.gov/Archives/edgar/data/"
    )

    ALLOWED_FORMS = {"10-K", "10-Q"}

    def __init__(
        self,
        sec_provider,
        user_agent: str,
        output_dir: str = "data/filings",
        timeout: int = 30,
        session=None,
    ):
        if not user_agent or not user_agent.strip():
            raise ValueError("A valid SEC User-Agent is required.")

        self.sec_provider = sec_provider
        self.output_dir = Path(output_dir)
        self.timeout = timeout

        self.session = session or requests.Session()

        self.session.headers.update({
            "User-Agent": user_agent.strip(),
            "Accept-Encoding": "gzip, deflate",
        })

        # Retry transient HTTP failures.
        retry_strategy = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )

        adapter = HTTPAdapter(max_retries=retry_strategy)

        self.session.mount("https://", adapter)

    def _get_json(self, url: str) -> dict:
        try:
            response = self.session.get(
                url,
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()

        except (requests.RequestException, ValueError) as exc:
            raise SECFilingDownloaderError(
                f"Failed to retrieve SEC data: {url}"
            ) from exc

        if not isinstance(payload, dict):
            raise SECFilingDownloaderError(
                "SEC response must be a JSON object."
            )

        return payload

    @staticmethod
    def _validate_primary_document(filename: str) -> str:
        """
        Reject unsafe filenames and directory traversal.
        SEC primary document should be a simple filename.
        """
        if (
            not filename
            or filename in {".", ".."}
            or "/" in filename
            or "\\" in filename
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", filename)
        ):
            raise SECFilingDownloaderError(
                f"Invalid primary document filename: {filename}"
            )

        return filename

    def get_company_filings(
        self,
        ticker: str,
        forms: list[str] | None = None,
        limit: int = 10,
    ) -> list[SECFiling]:

        ticker = ticker.strip().upper()

        if not ticker:
            raise ValueError("Ticker cannot be empty.")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero.")

        forms = forms or ["10-K", "10-Q"]

        invalid_forms = set(forms) - self.ALLOWED_FORMS

        if invalid_forms:
            raise ValueError(
                f"Unsupported filing forms: {invalid_forms}"
            )

        cik = self.sec_provider.get_company_cik(ticker)

        # SEC submissions URL requires a 10-digit CIK.
        cik = str(cik).zfill(10)

        url = self.SUBMISSIONS_URL.format(cik)

        payload = self._get_json(url)

        recent = (
            payload.get("filings", {})
            .get("recent", {})
        )

        if not recent:
            raise FilingNotFoundError(
                f"No recent filing metadata found for {ticker}."
            )

        filings = []
        total = len(recent.get("accessionNumber", []))

        for index in range(total):

            form = recent["form"][index]

            if form not in forms:
                continue

            accession = recent["accessionNumber"][index]
            primary_document = recent["primaryDocument"][index]

            filing_date = recent["filingDate"][index]
            report_date = recent["reportDate"][index]

            accession_clean = accession.replace("-", "")

            if not re.fullmatch(r"\d{18}", accession_clean):
                raise SECFilingDownloaderError(
                    f"Invalid accession number: {accession}"
                )

            primary_document = self._validate_primary_document(
                primary_document
            )

            # SEC archive paths use the CIK without leading zeros.
            archive_cik = str(int(cik))

            filing_url = urljoin(
                self.ARCHIVES_BASE_URL,
                (
                    f"{archive_cik}/"
                    f"{accession_clean}/"
                    f"{primary_document}"
                ),
            )

            filings.append(
                SECFiling(
                    ticker=ticker,
                    cik=cik,
                    form=form,
                    filing_date=filing_date,
                    report_date=report_date or None,
                    accession_number=accession,
                    primary_document=primary_document,
                    filing_url=filing_url,
                )
            )

        filings.sort(
            key=lambda filing: filing.filing_date,
            reverse=True,
        )

        return filings[:limit]

    def download_filing(self, filing: SECFiling) -> SECFiling:

        # Keep each filing in its own directory.
        accession_dir = (
            self.output_dir
            / filing.ticker
            / filing.accession_number
        )

        accession_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        filename = self._validate_primary_document(
            filing.primary_document
        )

        destination = accession_dir / filename

        # Avoid downloading the same document repeatedly.
        if destination.exists() and destination.stat().st_size > 0:
            logger.info("Using existing filing: %s", destination)

            return filing.model_copy(
                update={"local_path": str(destination)}
            )

        try:
            response = self.session.get(
                filing.filing_url,
                timeout=self.timeout,
            )
            response.raise_for_status()

        except requests.RequestException as exc:
            raise SECFilingDownloaderError(
                f"Failed to download filing: {filing.filing_url}"
            ) from exc

        if not response.content:
            raise SECFilingDownloaderError(
                "SEC returned an empty filing document."
            )

        destination.write_bytes(response.content)

        logger.info("Downloaded SEC filing: %s", destination)

        return filing.model_copy(
            update={"local_path": str(destination)}
        )

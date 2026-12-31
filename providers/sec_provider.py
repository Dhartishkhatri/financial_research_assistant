
from typing import Any

import requests


class SECProviderError(Exception):
    """Base exception for SEC provider failures."""


class SECCompanyNotFoundError(SECProviderError):
    """Raised when a ticker cannot be resolved to an SEC company."""


class SECDataUnavailableError(SECProviderError):
    """Raised when SEC data is unavailable or incomplete."""


class SECProvider:
    """
    Client for publicly available SEC EDGAR data APIs.

    Responsibilities:
    - Resolve stock tickers to SEC CIK identifiers.
    - Retrieve company XBRL facts.
    - Handle HTTP and response errors.
    """

    TICKER_MAPPING_URL = (
        "https://www.sec.gov/files/company_tickers.json"
    )

    COMPANY_FACTS_URL = (
        "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    )

    def __init__(
        self,
        user_agent: str,
        timeout: int = 20,
        session: requests.Session | None = None,
    ):
        if not user_agent or not user_agent.strip():
            raise ValueError(
                "A valid SEC User-Agent must be provided."
            )

        if timeout <= 0:
            raise ValueError("Timeout must be positive.")

        self.timeout = timeout
        self.session = session or requests.Session()

        self.headers = {
            "User-Agent": user_agent.strip(),
            "Accept-Encoding": "gzip, deflate",
        }

        # Loaded once and reused during this provider's lifetime.
        self._ticker_mapping: dict[str, str] | None = None

    def _get_json(self, url: str) -> dict[str, Any]:
        """Make an HTTP GET request and return validated JSON."""

        try:
            response = self.session.get(
                url,
                headers=self.headers,
                timeout=self.timeout,
            )

            response.raise_for_status()

            payload = response.json()

        except requests.RequestException as exc:
            raise SECProviderError(
                f"SEC HTTP request failed: {exc}"
            ) from exc

        except ValueError as exc:
            raise SECProviderError(
                "SEC returned an invalid JSON response."
            ) from exc

        if not isinstance(payload, dict):
            raise SECProviderError(
                "Unexpected SEC response structure."
            )

        return payload

    def _load_ticker_mapping(self) -> dict[str, str]:
        """Download and cache SEC ticker-to-CIK mapping."""

        if self._ticker_mapping is not None:
            return self._ticker_mapping

        payload = self._get_json(self.TICKER_MAPPING_URL)

        mapping = {}

        for company in payload.values():
            if not isinstance(company, dict):
                continue

            ticker = company.get("ticker")
            cik = company.get("cik_str")

            if not ticker or cik is None:
                continue

            normalized_ticker = str(ticker).strip().upper()

            try:
                normalized_cik = f"{int(cik):010d}"
            except (ValueError, TypeError):
                continue

            mapping[normalized_ticker] = normalized_cik

        if not mapping:
            raise SECDataUnavailableError(
                "SEC ticker mapping contains no usable records."
            )

        self._ticker_mapping = mapping

        return mapping

    def get_company_cik(self, ticker: str) -> str:
        """
        Resolve a stock ticker to its ten-digit SEC CIK.
        """

        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Ticker cannot be empty.")

        normalized_ticker = ticker.strip().upper()

        mapping = self._load_ticker_mapping()

        cik = mapping.get(normalized_ticker)

        if cik is None:
            raise SECCompanyNotFoundError(
                f"No SEC CIK found for ticker {normalized_ticker}."
            )

        return cik

    def get_company_facts(
        self,
        ticker: str,
    ) -> dict[str, Any]:
        """
        Retrieve the raw XBRL Company Facts JSON for a company.
        """

        cik = self.get_company_cik(ticker)

        url = self.COMPANY_FACTS_URL.format(cik=cik)

        payload = self._get_json(url)

        if not isinstance(payload.get("facts"), dict):
            raise SECDataUnavailableError(
                f"No XBRL facts available for ticker {ticker}."
            )

        return payload

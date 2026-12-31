
import logging
import time

from collections.abc import Callable
from typing import Any, TypeVar

from providers.yfinance_provider import (
    YFinanceProvider,
    ProviderError,
    InvalidTickerError,
    DataUnavailableError,
)
from services.financial_normalizer import FinancialNormalizer
from schemas.financial_schemas import (
    CompanyProfile,
    FinancialStatement,
)


logger = logging.getLogger(__name__)

T = TypeVar("T")


class MarketDataServiceError(Exception):
    """Raised when the market data service cannot complete a request."""


class MarketDataService:
    """
    Application-facing service for company profiles and financial data.

    Responsibilities:
    - Coordinate provider and normalizer.
    - Retry transient provider failures.
    - Cache successful results.
    - Log important operations.
    """

    def __init__(
        self,
        provider: YFinanceProvider | None = None,
        normalizer: FinancialNormalizer | None = None,
        max_attempts: int = 3,
        base_delay_seconds: float = 0.5,
        cache_ttl_seconds: int = 300,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        if base_delay_seconds < 0:
            raise ValueError("base_delay_seconds cannot be negative.")

        if cache_ttl_seconds < 0:
            raise ValueError("cache_ttl_seconds cannot be negative.")

        self.provider = (
            provider if provider is not None else YFinanceProvider()
        )
        self.normalizer = (
            normalizer if normalizer is not None
            else FinancialNormalizer()
        )

        self.max_attempts = max_attempts
        self.base_delay_seconds = base_delay_seconds
        self.cache_ttl_seconds = cache_ttl_seconds

        # Injectable functions make retry and cache behavior testable.
        self.sleep_fn = sleep_fn
        self.clock = clock

        # Cache format:
        # key -> (expiration_timestamp, cached_value)
        self._cache: dict[str, tuple[float, Any]] = {}

    def get_company_profile(self, ticker: str) -> CompanyProfile:
        normalized_ticker = self._validate_ticker(ticker)
        cache_key = f"profile:{normalized_ticker}"

        cached = self._get_cached(cache_key)

        if cached is not None:
            logger.info(
                "Company profile cache hit for %s",
                normalized_ticker,
            )
            return cached.model_copy(deep=True)

        logger.info(
            "Retrieving company profile for %s",
            normalized_ticker,
        )

        try:
            raw_info = self._execute_with_retry(
                operation=f"company profile for {normalized_ticker}",
                function=lambda: self.provider.get_company_info(
                    normalized_ticker
                ),
            )

            profile = self._normalize_company_profile(
                normalized_ticker,
                raw_info,
            )

            self._set_cached(cache_key, profile)

            return profile.model_copy(deep=True)

        except Exception as exc:
            logger.exception(
                "Company profile retrieval failed for %s",
                normalized_ticker,
            )

            raise MarketDataServiceError(
                f"Could not retrieve company profile for "
                f"{normalized_ticker}: {exc}"
            ) from exc

    def get_annual_income_statements(
        self,
        ticker: str,
    ) -> list[FinancialStatement]:

        normalized_ticker = self._validate_ticker(ticker)
        cache_key = f"annual_statements:{normalized_ticker}"

        cached = self._get_cached(cache_key)

        if cached is not None:
            logger.info(
                "Annual statements cache hit for %s",
                normalized_ticker,
            )
            return [
                statement.model_copy(deep=True)
                for statement in cached
            ]

        logger.info(
            "Retrieving annual statements for %s",
            normalized_ticker,
        )

        try:
            # Reuses the company-profile cache.
            profile = self.get_company_profile(normalized_ticker)

            raw_statement = self._execute_with_retry(
                operation=f"annual income statement for {normalized_ticker}",
                function=lambda: (
                    self.provider.get_annual_income_statement(
                        normalized_ticker
                    )
                ),
            )

            statements = self.normalizer.normalize_income_statement(
                ticker=normalized_ticker,
                statement=raw_statement,
                currency=profile.currency,
            )

            if not statements:
                raise MarketDataServiceError(
                    f"No annual statements found for {normalized_ticker}."
                )

            self._set_cached(cache_key, statements)

            return [
                statement.model_copy(deep=True)
                for statement in statements
            ]

        except Exception as exc:
            logger.exception(
                "Annual statement retrieval failed for %s",
                normalized_ticker,
            )

            raise MarketDataServiceError(
                f"Could not retrieve annual financial statements "
                f"for {normalized_ticker}: {exc}"
            ) from exc

    def _execute_with_retry(
        self,
        operation: str,
        function: Callable[[], T],
    ) -> T:
        """
        Retry transient provider failures with exponential backoff.

        Invalid tickers and unavailable data are terminal failures.
        """

        for attempt in range(1, self.max_attempts + 1):
            try:
                return function()

            except (InvalidTickerError, DataUnavailableError):
                logger.warning(
                    "Non-retryable failure for %s",
                    operation,
                )
                raise

            except ProviderError:
                if attempt == self.max_attempts:
                    logger.exception(
                        "All %s attempts failed for %s",
                        self.max_attempts,
                        operation,
                    )
                    raise

                delay = (
                    self.base_delay_seconds * (2 ** (attempt - 1))
                )

                logger.warning(
                    "Attempt %s/%s failed for %s. "
                    "Retrying in %.2f seconds.",
                    attempt,
                    self.max_attempts,
                    operation,
                    delay,
                )

                self.sleep_fn(delay)

        raise RuntimeError("Unexpected retry execution state.")

    def _get_cached(self, key: str) -> Any | None:
        if self.cache_ttl_seconds == 0:
            return None

        entry = self._cache.get(key)

        if entry is None:
            return None

        expires_at, value = entry

        if self.clock() >= expires_at:
            self._cache.pop(key, None)
            logger.debug("Cache expired for key %s", key)
            return None

        return value

    def _set_cached(self, key: str, value: Any) -> None:
        if self.cache_ttl_seconds == 0:
            return

        expires_at = self.clock() + self.cache_ttl_seconds
        self._cache[key] = (expires_at, value)

    def clear_cache(self) -> None:
        """Clear all cached market data."""
        self._cache.clear()
        logger.info("Market data cache cleared.")

    @staticmethod
    def _validate_ticker(ticker: str) -> str:
        if not isinstance(ticker, str) or not ticker.strip():
            raise MarketDataServiceError(
                "A valid ticker symbol must be provided."
            )

        return ticker.strip().upper()

    @staticmethod
    def _normalize_company_profile(
        ticker: str,
        raw_info: dict[str, Any],
    ) -> CompanyProfile:

        if not isinstance(raw_info, dict) or not raw_info:
            raise MarketDataServiceError(
                f"No company metadata available for {ticker}."
            )

        company_name = (
            raw_info.get("longName")
            or raw_info.get("shortName")
        )

        if not company_name:
            raise MarketDataServiceError(
                f"Company name is missing for {ticker}."
            )

        return CompanyProfile(
            ticker=ticker,
            company_name=company_name,
            exchange=raw_info.get("exchange"),
            sector=raw_info.get("sector"),
            industry=raw_info.get("industry"),
            currency=raw_info.get("currency") or "USD",
            country=raw_info.get("country") or "US",
        )

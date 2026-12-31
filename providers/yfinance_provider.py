
import re
from typing import Any, Callable

import pandas as pd
import yfinance as yf


class ProviderError(Exception):
    """Base exception for financial data provider errors."""


class InvalidTickerError(ProviderError):
    """Raised when a ticker has an invalid format."""


class DataUnavailableError(ProviderError):
    """Raised when the provider cannot return requested data."""


class YFinanceProvider:
    """
    Responsible only for retrieving raw financial data
    from Yahoo Finance through yfinance.
    """

    def __init__(
        self,
        ticker_factory: Callable = yf.Ticker,
    ):
        self.ticker_factory = ticker_factory

    @staticmethod
    def _normalize_ticker(ticker: str) -> str:
        if not isinstance(ticker, str):
            raise InvalidTickerError(
                "Ticker must be a string."
            )

        ticker = ticker.strip().upper()

        if not ticker:
            raise InvalidTickerError(
                "Ticker cannot be empty."
            )

        # Basic US ticker format validation.
        # Examples: MSFT, AAPL, BRK-B, BF.B
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,9}", ticker):
            raise InvalidTickerError(
                f"Invalid ticker format: {ticker}"
            )

        return ticker

    def _get_ticker_object(self, ticker: str):
        normalized_ticker = self._normalize_ticker(ticker)

        try:
            return self.ticker_factory(normalized_ticker)

        except Exception as exc:
            raise ProviderError(
                f"Could not initialize provider for {normalized_ticker}"
            ) from exc

    def get_company_info(self, ticker: str) -> dict[str, Any]:
        """
        Retrieve raw company information from Yahoo Finance.
        """

        normalized_ticker = self._normalize_ticker(ticker)
        stock = self._get_ticker_object(normalized_ticker)

        try:
            info = stock.info

            if not isinstance(info, dict) or not info:
                raise DataUnavailableError(
                    f"No company information available for {normalized_ticker}"
                )

            return info

        except DataUnavailableError:
            raise

        except Exception as exc:
            raise ProviderError(
                f"Failed to retrieve company information for {normalized_ticker}"
            ) from exc

    def get_annual_income_statement(
        self,
        ticker: str,
    ) -> pd.DataFrame:
        """
        Retrieve raw annual income statement from Yahoo Finance.
        """

        normalized_ticker = self._normalize_ticker(ticker)
        stock = self._get_ticker_object(normalized_ticker)

        try:
            statement = stock.income_stmt

            if statement is None or statement.empty:
                raise DataUnavailableError(
                    f"No annual income statement available for {normalized_ticker}"
                )

            return statement.copy()

        except DataUnavailableError:
            raise

        except Exception as exc:
            raise ProviderError(
                f"Failed to retrieve income statement for {normalized_ticker}"
            ) from exc

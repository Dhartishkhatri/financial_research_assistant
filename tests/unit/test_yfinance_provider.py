
import pandas as pd
import pytest

from providers.yfinance_provider import (
    YFinanceProvider,
    InvalidTickerError,
    DataUnavailableError,
)


class MockTicker:
    """Fake yfinance ticker for testing."""

    def __init__(self, ticker):
        self.ticker = ticker

    @property
    def info(self):
        return {
            "symbol": self.ticker,
            "longName": "Microsoft Corporation",
            "sector": "Technology",
        }

    @property
    def income_stmt(self):
        return pd.DataFrame(
            {
                pd.Timestamp("2025-06-30"): [1000, 600],
                pd.Timestamp("2024-06-30"): [900, 500],
            },
            index=["Total Revenue", "Gross Profit"],
        )


class EmptyMockTicker:
    @property
    def info(self):
        return {}

    @property
    def income_stmt(self):
        return pd.DataFrame()


def test_ticker_normalization():

    provider = YFinanceProvider(
        ticker_factory=MockTicker
    )

    info = provider.get_company_info(" msft ")

    assert info["symbol"] == "MSFT"


def test_get_company_info():

    provider = YFinanceProvider(
        ticker_factory=MockTicker
    )

    info = provider.get_company_info("MSFT")

    assert info["longName"] == "Microsoft Corporation"
    assert info["sector"] == "Technology"


def test_get_annual_income_statement():

    provider = YFinanceProvider(
        ticker_factory=MockTicker
    )

    statement = provider.get_annual_income_statement("MSFT")

    assert not statement.empty
    assert "Total Revenue" in statement.index
    assert len(statement.columns) == 2


def test_invalid_ticker():

    provider = YFinanceProvider(
        ticker_factory=MockTicker
    )

    with pytest.raises(InvalidTickerError):
        provider.get_company_info("MSFT@123")


def test_empty_company_information():

    provider = YFinanceProvider(
        ticker_factory=lambda ticker: EmptyMockTicker()
    )

    with pytest.raises(DataUnavailableError):
        provider.get_company_info("MSFT")


def test_empty_income_statement():

    provider = YFinanceProvider(
        ticker_factory=lambda ticker: EmptyMockTicker()
    )

    with pytest.raises(DataUnavailableError):
        provider.get_annual_income_statement("MSFT")

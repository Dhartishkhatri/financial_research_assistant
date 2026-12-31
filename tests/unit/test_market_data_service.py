
from datetime import date
from decimal import Decimal
from unittest.mock import Mock

import pandas as pd
import pytest

from services.market_data_service import (
    MarketDataService,
    MarketDataServiceError,
)

from schemas.financial_schemas import (
    FinancialStatement,
    FinancialPeriod,
    FinancialMetric,
    DataSourceMetadata,
    DataQualityReport,
    MetricStatus,
    MetricUnit,
    PeriodType,
    CompanyProfile
)


@pytest.fixture
def mock_provider():
    provider = Mock()

    provider.get_company_info.return_value = {
        "longName": "Apple Inc.",
        "shortName": "Apple",
        "exchange": "NMS",
        "sector": "Technology",
        "industry": "Consumer Electronics",
        "currency": "USD",
        "country": "United States",
    }

    provider.get_annual_income_statement.return_value = (
        pd.DataFrame(
            {
                pd.Timestamp("2025-06-30"): [1000, 250],
            },
            index=["Total Revenue", "Net Income"],
        )
    )

    return provider


@pytest.fixture
def mock_normalizer():
    normalizer = Mock()

    statement = FinancialStatement(
        ticker="AAPL",
        period=FinancialPeriod(
            period_type=PeriodType.ANNUAL,
            fiscal_year=2025,
            period_start=None,
            period_end=date(2025, 6, 30),
        ),
        currency="USD",
        metrics={
            "revenue": FinancialMetric(
                value=Decimal("1000"),
                unit=MetricUnit.CURRENCY,
                currency="USD",
                status=MetricStatus.REPORTED,
            )
        },
        source=DataSourceMetadata(
            provider="yfinance",
        ),
        data_quality=DataQualityReport(
            missing_fields=[],
            warnings=[],
            validation_errors=[],
        ),
    )

    normalizer.normalize_income_statement.return_value = [
        statement
    ]

    return normalizer

def test_get_company_profile(mock_provider):
    service = MarketDataService(provider=mock_provider)

    profile = service.get_company_profile("aapl")

    assert isinstance(profile, CompanyProfile)
    assert profile.ticker == "AAPL"
    assert profile.company_name == "Apple Inc."
    assert profile.currency == "USD"

    mock_provider.get_company_info.assert_called_once_with("AAPL")


def test_get_annual_income_statements(
    mock_provider,
    mock_normalizer,
):
    service = MarketDataService(
        provider=mock_provider,
        normalizer=mock_normalizer,
    )

    statements = service.get_annual_income_statements("aapl")

    assert len(statements) == 1
    assert statements[0].ticker == "AAPL"

    mock_normalizer.normalize_income_statement.assert_called_once()

    call_kwargs = (
        mock_normalizer.normalize_income_statement.call_args.kwargs
    )

    assert call_kwargs["ticker"] == "AAPL"
    assert call_kwargs["currency"] == "USD"


def test_invalid_ticker_raises_error():
    service = MarketDataService()

    with pytest.raises(MarketDataServiceError):
        service.get_company_profile("  ")


def test_missing_company_name_raises_error(mock_provider):
    mock_provider.get_company_info.return_value = {
        "currency": "USD"
    }

    service = MarketDataService(provider=mock_provider)

    with pytest.raises(MarketDataServiceError):
        service.get_company_profile("AAPL")


def test_provider_error_is_wrapped(mock_provider):
    mock_provider.get_company_info.side_effect = RuntimeError(
        "Provider unavailable"
    )

    service = MarketDataService(provider=mock_provider)

    with pytest.raises(MarketDataServiceError):
        service.get_company_profile("AAPL")


from providers.yfinance_provider import (
    ProviderError,
    DataUnavailableError,
)


def test_provider_error_is_retried(mock_provider):
    mock_provider.get_company_info.side_effect = [
        ProviderError("Temporary network error"),
        mock_provider.get_company_info.return_value,
    ]

    sleep_calls = []

    service = MarketDataService(
        provider=mock_provider,
        max_attempts=3,
        base_delay_seconds=0.5,
        sleep_fn=sleep_calls.append,
    )

    profile = service.get_company_profile("AAPL")

    assert profile.ticker == "AAPL"
    assert mock_provider.get_company_info.call_count == 2
    assert sleep_calls == [0.5]


def test_provider_error_stops_after_max_attempts(mock_provider):
    mock_provider.get_company_info.side_effect = ProviderError(
        "Persistent provider failure"
    )

    sleep_calls = []

    service = MarketDataService(
        provider=mock_provider,
        max_attempts=3,
        sleep_fn=sleep_calls.append,
    )

    with pytest.raises(MarketDataServiceError):
        service.get_company_profile("AAPL")

    assert mock_provider.get_company_info.call_count == 3
    assert sleep_calls == [0.5, 1.0]


def test_unavailable_data_is_not_retried(mock_provider):
    mock_provider.get_company_info.side_effect = DataUnavailableError(
        "No data available"
    )

    service = MarketDataService(
        provider=mock_provider,
        max_attempts=3,
        sleep_fn=lambda _: None,
    )

    with pytest.raises(MarketDataServiceError):
        service.get_company_profile("AAPL")

    assert mock_provider.get_company_info.call_count == 1


def test_company_profile_is_cached(mock_provider):
    service = MarketDataService(provider=mock_provider)

    first_profile = service.get_company_profile("AAPL")
    second_profile = service.get_company_profile("AAPL")

    assert first_profile == second_profile
    assert mock_provider.get_company_info.call_count == 1


def test_cache_returns_independent_copies(mock_provider):
    service = MarketDataService(provider=mock_provider)

    first_profile = service.get_company_profile("AAPL")
    first_profile.company_name = "Modified Name"

    second_profile = service.get_company_profile("AAPL")

    assert second_profile.company_name == "Apple Inc."


def test_cache_expires(mock_provider):
    current_time = [100.0]

    service = MarketDataService(
        provider=mock_provider,
        cache_ttl_seconds=10,
        clock=lambda: current_time[0],
    )

    service.get_company_profile("AAPL")

    assert mock_provider.get_company_info.call_count == 1

    # Advance the simulated clock beyond the TTL.
    current_time[0] = 111.0

    service.get_company_profile("AAPL")

    assert mock_provider.get_company_info.call_count == 2


def test_clear_cache(mock_provider):
    service = MarketDataService(provider=mock_provider)

    service.get_company_profile("AAPL")
    service.clear_cache()
    service.get_company_profile("AAPL")

    assert mock_provider.get_company_info.call_count == 2

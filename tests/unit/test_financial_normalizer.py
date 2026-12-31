
from datetime import date, datetime, timezone
from decimal import Decimal

import pandas as pd
import pytest

from services.financial_normalizer import (
    FinancialNormalizer,
    NormalizationError,
)
from schemas.financial_schemas import MetricStatus


@pytest.fixture
def normalizer():
    return FinancialNormalizer()


@pytest.fixture
def sample_statement():
    return pd.DataFrame(
        {
            pd.Timestamp("2025-06-30"): [
                281_000_000_000,
                90_000_000_000,
                193_000_000_000,
                120_000_000_000,
                101_000_000_000,
                130_000_000_000,
            ],
            pd.Timestamp("2024-06-30"): [
                245_000_000_000,
                75_000_000_000,
                170_000_000_000,
                105_000_000_000,
                88_000_000_000,
                115_000_000_000,
            ],
        },
        index=[
            "Total Revenue",
            "Cost Of Revenue",
            "Gross Profit",
            "Operating Income",
            "Net Income",
            "EBITDA",
        ],
    )


def test_normalizes_multiple_periods(normalizer, sample_statement):
    results = normalizer.normalize_income_statement(
        "AAPL",
        sample_statement,
    )

    assert len(results) == 2
    assert results[0].ticker == "AAPL"
    assert results[0].period.period_end == date(2025, 6, 30)
    assert results[1].period.period_end == date(2024, 6, 30)


def test_converts_values_to_decimal(normalizer, sample_statement):
    results = normalizer.normalize_income_statement(
        "AAPL",
        sample_statement,
    )

    revenue = results[0].metrics["revenue"]

    assert revenue.value == Decimal("281000000000")
    assert isinstance(revenue.value, Decimal)
    assert revenue.status == MetricStatus.REPORTED


def test_missing_value_is_not_zero(normalizer):
    statement = pd.DataFrame(
        {
            pd.Timestamp("2025-06-30"): [1000, float("nan")]
        },
        index=["Total Revenue", "Net Income"],
    )

    results = normalizer.normalize_income_statement(
        "AAPL",
        statement,
    )

    net_income = results[0].metrics["net_income"]

    assert net_income.value is None
    assert net_income.status == MetricStatus.MISSING
    assert "net_income" in results[0].data_quality.missing_fields


def test_absent_row_is_recorded_as_missing(normalizer):
    statement = pd.DataFrame(
        {
            pd.Timestamp("2025-06-30"): [1000]
        },
        index=["Total Revenue"],
    )

    results = normalizer.normalize_income_statement(
        "AAPL",
        statement,
    )

    assert results[0].metrics["ebitda"].value is None
    assert "ebitda" in results[0].data_quality.missing_fields


def test_unknown_rows_generate_warning(normalizer):
    statement = pd.DataFrame(
        {
            pd.Timestamp("2025-06-30"): [1000, 200]
        },
        index=["Total Revenue", "Unrecognized Provider Metric"],
    )

    results = normalizer.normalize_income_statement(
        "AAPL",
        statement,
    )

    assert any(
        "Unrecognized Provider Metric" in warning
        for warning in results[0].data_quality.warnings
    )


def test_retrieval_timestamp_can_be_injected(
    normalizer,
    sample_statement,
):
    fixed_time = datetime(
        2026, 1, 1, 12, 0, tzinfo=timezone.utc
    )

    results = normalizer.normalize_income_statement(
        "AAPL",
        sample_statement,
        retrieved_at=fixed_time,
    )

    assert results[0].source.retrieved_at == fixed_time


def test_empty_dataframe_raises_error(normalizer):
    with pytest.raises(NormalizationError):
        normalizer.normalize_income_statement(
            "AAPL",
            pd.DataFrame(),
        )


def test_non_finite_value_raises_error(normalizer):
    statement = pd.DataFrame(
        {
            pd.Timestamp("2025-06-30"): [float("inf")]
        },
        index=["Total Revenue"],
    )

    with pytest.raises(NormalizationError):
        normalizer.normalize_income_statement(
            "AAPL",
            statement,
        )

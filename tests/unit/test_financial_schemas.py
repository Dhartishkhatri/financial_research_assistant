
import pytest

from datetime import date
from decimal import Decimal
from pydantic import ValidationError

from schemas.financial_schemas import (
    FinancialMetric,
    MetricUnit,
    MetricStatus,
    FinancialPeriod,
    PeriodType,
)


def test_valid_currency_metric():

    metric = FinancialMetric(
        value=Decimal("100000000"),
        unit=MetricUnit.CURRENCY,
        currency="USD",
    )

    assert metric.value == Decimal("100000000")
    assert metric.currency == "USD"


def test_missing_metric():

    metric = FinancialMetric(
        value=None,
        unit=MetricUnit.CURRENCY,
        currency="USD",
        status=MetricStatus.MISSING,
    )

    assert metric.value is None
    assert metric.status == MetricStatus.MISSING


def test_reported_metric_cannot_be_missing():

    with pytest.raises(ValidationError):

        FinancialMetric(
            value=None,
            unit=MetricUnit.CURRENCY,
            currency="USD",
        )


def test_missing_metric_cannot_have_value():

    with pytest.raises(ValidationError):

        FinancialMetric(
            value=Decimal("100"),
            unit=MetricUnit.CURRENCY,
            currency="USD",
            status=MetricStatus.MISSING,
        )


def test_currency_is_required():

    with pytest.raises(ValidationError):

        FinancialMetric(
            value=Decimal("100"),
            unit=MetricUnit.CURRENCY,
        )


def test_invalid_financial_period():

    with pytest.raises(ValidationError):

        FinancialPeriod(
            period_type=PeriodType.ANNUAL,
            fiscal_year=2025,
            period_start=date(2025, 12, 31),
            period_end=date(2025, 1, 1),
        )


def test_valid_financial_period():

    period = FinancialPeriod(
        period_type=PeriodType.ANNUAL,
        fiscal_year=2025,
        period_start=date(2024, 7, 1),
        period_end=date(2025, 6, 30),
    )

    assert period.fiscal_year == 2025

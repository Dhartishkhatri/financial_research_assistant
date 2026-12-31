
from datetime import date
from decimal import Decimal

import pytest

from services.sec_xbrl_normalizer import (
    SECXBRLNormalizer,
    SECNormalizationError,
)
from schemas.financial_schemas import MetricStatus, PeriodType


@pytest.fixture
def normalizer():
    return SECXBRLNormalizer()


def make_fact(
    value,
    start="2023-10-01",
    end="2024-09-28",
    fiscal_year=2024,
    fiscal_period="FY",
    form="10-K",
    filed="2024-11-01",
    accession="0000320193-24-000001",
):
    """Build one SEC Company Facts observation."""

    return {
        "start": start,
        "end": end,
        "val": value,
        "accn": accession,
        "fy": fiscal_year,
        "fp": fiscal_period,
        "form": form,
        "filed": filed,
    }


def make_company_facts(revenue_facts=None, operating_income_facts=None):
    """Build a minimal SEC Company Facts payload."""

    us_gaap = {}

    if revenue_facts is not None:
        us_gaap[
            "RevenueFromContractWithCustomerExcludingAssessedTax"
        ] = {
            "label": "Revenue from Contract with Customer",
            "units": {
                "USD": revenue_facts
            },
        }

    if operating_income_facts is not None:
        us_gaap["OperatingIncomeLoss"] = {
            "label": "Operating Income",
            "units": {
                "USD": operating_income_facts
            },
        }

    return {
        "entityName": "Apple Inc.",
        "facts": {
            "us-gaap": us_gaap,
        },
    }


def test_normalizes_valid_annual_10k(normalizer):
    company_facts = make_company_facts(
        revenue_facts=[
            make_fact(value=391_000_000_000)
        ]
    )

    statements = normalizer.normalize_income_statement(
        ticker="AAPL",
        company_facts=company_facts,
    )

    assert len(statements) == 1

    statement = statements[0]

    assert statement.ticker == "AAPL"
    assert statement.period.period_type == PeriodType.ANNUAL
    assert statement.period.fiscal_year == 2024
    assert statement.period.period_start == date(2023, 10, 1)
    assert statement.period.period_end == date(2024, 9, 28)

    revenue = statement.metrics["revenue"]

    assert revenue.value == Decimal("391000000000")
    assert revenue.status == MetricStatus.REPORTED
    assert (
        revenue.source_tag
        == "RevenueFromContractWithCustomerExcludingAssessedTax"
    )

    assert statement.source.provider == "sec_edgar"
    assert statement.source.filing_date == date(2024, 11, 1)
    assert (
        statement.source.accession_number
        == "0000320193-24-000001"
    )


def test_excludes_quarterly_10q_facts(normalizer):
    company_facts = make_company_facts(
        revenue_facts=[
            make_fact(
                value=90_000_000_000,
                start="2024-07-01",
                end="2024-09-28",
                fiscal_year=2024,
                fiscal_period="Q4",
                form="10-Q",
            )
        ]
    )

    statements = normalizer.normalize_income_statement(
        ticker="AAPL",
        company_facts=company_facts,
    )

    assert statements == []


def test_missing_metric_is_explicitly_marked(normalizer):
    # Operating income exists, but revenue does not.
    company_facts = make_company_facts(
        operating_income_facts=[
            make_fact(value=120_000_000_000)
        ]
    )

    statements = normalizer.normalize_income_statement(
        ticker="AAPL",
        company_facts=company_facts,
    )

    assert len(statements) == 1

    statement = statements[0]

    revenue = statement.metrics["revenue"]

    assert revenue.value is None
    assert revenue.status == MetricStatus.MISSING

    assert "revenue" in statement.data_quality.missing_fields


def test_invalid_numeric_value_does_not_crash(normalizer):
    company_facts = make_company_facts(
        revenue_facts=[
            make_fact(value="not-a-number")
        ]
    )

    statements = normalizer.normalize_income_statement(
        ticker="AAPL",
        company_facts=company_facts,
    )

    assert len(statements) == 1

    revenue = statements[0].metrics["revenue"]

    assert revenue.value is None
    assert revenue.status == MetricStatus.MISSING


def test_selects_latest_filed_version_for_same_period(normalizer):
    company_facts = make_company_facts(
        revenue_facts=[
            make_fact(
                value=390_000_000_000,
                filed="2024-11-01",
                accession="0000320193-24-000001",
            ),
            make_fact(
                value=391_000_000_000,
                filed="2025-02-01",
                form="10-K/A",
                accession="0000320193-25-000002",
            ),
        ]
    )

    statements = normalizer.normalize_income_statement(
        ticker="AAPL",
        company_facts=company_facts,
    )

    assert len(statements) == 1

    statement = statements[0]
    revenue = statement.metrics["revenue"]

    assert revenue.value == Decimal("391000000000")
    assert statement.source.filing_date == date(2025, 2, 1)
    assert (
        statement.source.accession_number
        == "0000320193-25-000002"
    )


@pytest.mark.parametrize(
    "invalid_payload",
    [
        None,
        {},
        {"entityName": "Apple Inc."},
    ],
)
def test_rejects_invalid_company_facts_payload(
    normalizer,
    invalid_payload,
):
    with pytest.raises(SECNormalizationError):
        normalizer.normalize_income_statement(
            ticker="AAPL",
            company_facts=invalid_payload,
        )

def test_excludes_short_duration_10k_facts(normalizer):
    """
    Income statement metrics must represent an annual period.
    A 10-K label alone does not guarantee an annual duration.
    """
    company_facts = make_company_facts(
        revenue_facts=[
            make_fact(
                value=90_000_000_000,
                start="2024-07-01",
                end="2024-09-28",
                fiscal_year=2024,
                fiscal_period="FY",
                form="10-K",
            )
        ]
    )

    statements = normalizer.normalize_income_statement(
        ticker="AAPL",
        company_facts=company_facts,
    )

    assert statements == []


def test_uses_fallback_concept_for_historical_period(normalizer):
    """
    Some companies change their XBRL concepts over time.
    We should not lose historical years just because the
    preferred concept is unavailable for those years.
    """
    company_facts = make_company_facts(
        revenue_facts=[
            make_fact(
                value=391_000_000_000,
                start="2023-10-01",
                end="2024-09-28",
                fiscal_year=2024,
            )
        ]
    )

    # Older year is reported using an alternative concept.
    company_facts["facts"]["us-gaap"]["Revenues"] = {
        "label": "Revenues",
        "units": {
            "USD": [
                make_fact(
                    value=383_000_000_000,
                    start="2022-09-25",
                    end="2023-09-30",
                    fiscal_year=2023,
                )
            ]
        },
    }

    statements = normalizer.normalize_income_statement(
        ticker="AAPL",
        company_facts=company_facts,
    )

    assert len(statements) == 2

    historical_statement = next(
        statement
        for statement in statements
        if statement.period.fiscal_year == 2023
    )

    revenue = historical_statement.metrics["revenue"]

    assert revenue.value == Decimal("383000000000")
    assert revenue.source_tag == "Revenues"


def test_skips_facts_with_missing_fiscal_year(normalizer):
    """
    Fiscal year should not silently be inferred from the
    calendar year of the period end.
    """
    company_facts = make_company_facts(
        revenue_facts=[
            make_fact(
                value=391_000_000_000,
                fiscal_year=None,
            )
        ]
    )

    statements = normalizer.normalize_income_statement(
        ticker="AAPL",
        company_facts=company_facts,
    )

    assert statements == []

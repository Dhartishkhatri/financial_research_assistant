
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

import pandas as pd

from schemas.financial_schemas import (
    DataQualityReport,
    DataSourceMetadata,
    FinancialMetric,
    FinancialPeriod,
    FinancialStatement,
    MetricStatus,
    MetricUnit,
    PeriodType,
)


class NormalizationError(Exception):
    """Raised when provider data cannot be normalized."""


class FinancialNormalizer:
    """
    Converts provider-specific annual income statement data
    into our canonical FinancialStatement models.
    """

    ROW_MAPPING = {
        "total revenue": ("revenue", MetricUnit.CURRENCY),
        "cost of revenue": ("cost_of_revenue", MetricUnit.CURRENCY),
        "gross profit": ("gross_profit", MetricUnit.CURRENCY),
        "operating income": ("operating_income", MetricUnit.CURRENCY),
        "net income": ("net_income", MetricUnit.CURRENCY),
        "ebitda": ("ebitda", MetricUnit.CURRENCY),
    }

    def normalize_income_statement(
        self,
        ticker: str,
        statement: pd.DataFrame,
        currency: str = "USD",
        retrieved_at: datetime | None = None,
    ) -> list[FinancialStatement]:
        """
        Normalize a DataFrame with financial metrics as rows
        and reporting-period end dates as columns.

        Returns one FinancialStatement per valid period.
        """

        if not isinstance(statement, pd.DataFrame):
            raise NormalizationError(
                "Expected income statement data as a pandas DataFrame."
            )

        if statement.empty:
            raise NormalizationError(
                f"No income statement data available for {ticker}."
            )

        ticker = ticker.strip().upper()
        currency = currency.strip().upper()

        if not ticker:
            raise NormalizationError("Ticker cannot be empty.")

        if not currency:
            raise NormalizationError("Currency cannot be empty.")

        retrieved_at = retrieved_at or datetime.now(timezone.utc)

        # Normalize provider row labels for matching.
        row_lookup: dict[str, Any] = {}

        for original_label in statement.index:
            normalized_label = self._normalize_label(original_label)

            if normalized_label in row_lookup:
                raise NormalizationError(
                    f"Duplicate income statement row: {original_label}"
                )

            row_lookup[normalized_label] = original_label

        # Identify rows that our canonical schema does not yet support.
        unmapped_rows = [
            str(original_label)
            for normalized_label, original_label in row_lookup.items()
            if normalized_label not in self.ROW_MAPPING
        ]

        results = []

        for column in statement.columns:
            try:
                period_end = self._parse_period_end(column)
            except (ValueError, TypeError):
                # Skip columns that do not represent valid dates.
                continue

            metrics = {}
            missing_fields = []
            warnings = [
                "Fiscal year is provisionally derived from period end. "
                "Verify against SEC filing metadata."
            ]

            if unmapped_rows:
                warnings.append(
                    "Unmapped provider rows: "
                    + ", ".join(unmapped_rows)
                )

            for provider_label, (
                canonical_name,
                metric_unit,
            ) in self.ROW_MAPPING.items():

                original_label = row_lookup.get(provider_label)

                if original_label is None:
                    raw_value = None
                else:
                    raw_value = statement.at[original_label, column]

                metric_value = self._to_decimal(raw_value)

                if metric_value is None:
                    metrics[canonical_name] = FinancialMetric(
                        value=None,
                        unit=metric_unit,
                        currency=currency,
                        status=MetricStatus.MISSING,
                        source_tag=(
                            str(original_label)
                            if original_label is not None
                            else None
                        ),
                    )
                    missing_fields.append(canonical_name)
                else:
                    metrics[canonical_name] = FinancialMetric(
                        value=metric_value,
                        unit=metric_unit,
                        currency=currency,
                        status=MetricStatus.REPORTED,
                        source_tag=str(original_label),
                    )

            period = FinancialPeriod(
                period_type=PeriodType.ANNUAL,
                fiscal_year=period_end.year,
                period_start=None,
                period_end=period_end,
            )

            source = DataSourceMetadata(
                provider="yfinance",
                retrieved_at=retrieved_at,
            )

            quality_report = DataQualityReport(
                missing_fields=missing_fields,
                warnings=warnings,
                validation_errors=[],
            )

            financial_statement = FinancialStatement(
                ticker=ticker,
                period=period,
                currency=currency,
                metrics=metrics,
                source=source,
                data_quality=quality_report,
            )

            results.append(financial_statement)

        if not results:
            raise NormalizationError(
                "No valid reporting-period dates found in DataFrame columns."
            )

        # Return newest reporting period first.
        results.sort(
            key=lambda item: item.period.period_end,
            reverse=True,
        )

        return results

    @staticmethod
    def _normalize_label(label: Any) -> str:
        """Normalize row labels for consistent matching."""
        return " ".join(str(label).strip().lower().split())

    @staticmethod
    def _parse_period_end(value: Any) -> date:
        """Convert a provider column label into a Python date."""
        if isinstance(value, date) and not isinstance(value, datetime):
            return value

        parsed = pd.Timestamp(value)

        if pd.isna(parsed):
            raise ValueError(f"Invalid reporting date: {value}")

        return parsed.date()

    @staticmethod
    def _to_decimal(value: Any) -> Decimal | None:
        """
        Convert a scalar financial value to Decimal.

        Missing values become None.
        Non-finite numeric values are rejected.
        """

        if value is None or value is pd.NA:
            return None

        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        if isinstance(value, bool):
            raise NormalizationError(
                "Boolean values are not valid financial metrics."
            )

        try:
            decimal_value = Decimal(str(value))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise NormalizationError(
                f"Cannot convert {value!r} to Decimal."
            ) from exc

        if not decimal_value.is_finite():
            raise NormalizationError(
                f"Non-finite financial value encountered: {value!r}"
            )

        return decimal_value

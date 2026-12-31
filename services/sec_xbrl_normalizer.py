# services/sec_xbrl_normalizer.py

from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from schemas.financial_schemas import (
    FinancialMetric,
    FinancialPeriod,
    FinancialStatement,
    DataSourceMetadata,
    DataQualityReport,
    MetricUnit,
    MetricStatus,
    PeriodType,
)


class SECNormalizationError(Exception):
    """Raised when SEC XBRL data cannot be normalized."""


class SECXBRLNormalizer:

    CONCEPT_MAPPING = {
        "revenue": [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
        ],
        "cost_of_revenue": [
            "CostOfRevenue",
            "CostOfGoodsAndServicesSold",
        ],
        "gross_profit": [
            "GrossProfit",
        ],
        "operating_income": [
            "OperatingIncomeLoss",
        ],
        "net_income": [
            "NetIncomeLoss",
        ],
    }

    MIN_ANNUAL_DAYS = 330
    MAX_ANNUAL_DAYS = 380

    def __init__(self):
        self.currency = "USD"

    @staticmethod
    def _parse_date(value: str) -> date:
        try:
            return date.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise SECNormalizationError(
                f"Invalid SEC date: {value}"
            ) from exc

    @staticmethod
    def _to_decimal(value: Any) -> Decimal | None:
        if value is None or isinstance(value, bool):
            return None

        try:
            result = Decimal(str(value))
        except (InvalidOperation, ValueError, TypeError):
            return None

        if not result.is_finite():
            return None

        return result

    @staticmethod
    def _is_valid_fiscal_year(value: Any) -> bool:
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and 1900 <= value <= 2100
        )

    def _is_annual_duration(self, start: str, end: str) -> bool:
        try:
            start_date = self._parse_date(start)
            end_date = self._parse_date(end)
        except SECNormalizationError:
            return False

        if start_date >= end_date:
            return False

        duration_days = (end_date - start_date).days + 1

        return (
            self.MIN_ANNUAL_DAYS
            <= duration_days
            <= self.MAX_ANNUAL_DAYS
        )

    def _get_annual_facts(
        self,
        company_facts: dict,
        concepts: list[str],
    ) -> list[dict]:
        """
        Collect annual USD facts for every candidate concept.

        Concept priority is preserved so that fallback concepts
        can be selected independently for each reporting period.
        """

        us_gaap = company_facts.get("facts", {}).get(
            "us-gaap", {}
        )

        collected_facts = []

        for priority, concept in enumerate(concepts):
            concept_data = us_gaap.get(concept)

            if not concept_data:
                continue

            usd_facts = concept_data.get(
                "units", {}
            ).get("USD", [])

            for fact in usd_facts:

                if fact.get("form") not in ("10-K", "10-K/A"):
                    continue

                if fact.get("fp") != "FY":
                    continue

                if not self._is_valid_fiscal_year(fact.get("fy")):
                    continue

                start = fact.get("start")
                end = fact.get("end")
                filed = fact.get("filed")

                if not start or not end or not filed:
                    continue

                if not self._is_annual_duration(start, end):
                    continue

                try:
                    # Validate filing date as well.
                    self._parse_date(filed)
                except SECNormalizationError:
                    continue

                collected_facts.append({
                    **fact,
                    "_concept": concept,
                    "_concept_priority": priority,
                    "_label": concept_data.get("label"),
                })

        return collected_facts

    def _select_latest_annual_facts(
        self,
        facts: list[dict],
    ) -> list[dict]:
        """
        Select one fact per fiscal reporting period.

        Selection rules:
        1. Prefer the highest-priority XBRL concept.
        2. Within that concept, prefer the latest filed version.
        3. Use accession number as a deterministic tie-breaker.
        """

        grouped = {}

        for fact in facts:
            key = (
                fact["fy"],
                fact["start"],
                fact["end"],
            )

            grouped.setdefault(key, []).append(fact)

        selected = []

        for period_facts in grouped.values():

            best_priority = min(
                fact["_concept_priority"]
                for fact in period_facts
            )

            preferred_facts = [
                fact
                for fact in period_facts
                if fact["_concept_priority"] == best_priority
            ]

            latest_fact = max(
                preferred_facts,
                key=lambda fact: (
                    fact["filed"],
                    fact.get("accn") or "",
                ),
            )

            selected.append(latest_fact)

        return sorted(
            selected,
            key=lambda fact: (
                fact["end"],
                fact["fy"],
            ),
            reverse=True,
        )

    def normalize_income_statement(
        self,
        ticker: str,
        company_facts: dict,
        limit: int = 5,
    ) -> list[FinancialStatement]:

        if not isinstance(company_facts, dict):
            raise SECNormalizationError(
                "Company Facts payload must be a dictionary."
            )

        if not isinstance(company_facts.get("facts"), dict):
            raise SECNormalizationError(
                "SEC Company Facts payload has no valid facts."
            )

        if not company_facts["facts"]:
            raise SECNormalizationError(
                "SEC Company Facts payload has no facts."
            )

        if not isinstance(ticker, str) or not ticker.strip():
            raise SECNormalizationError(
                "Ticker must be a non-empty string."
            )

        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise SECNormalizationError(
                "Limit must be a positive integer."
            )

        retrieved_at = datetime.now(timezone.utc)

        normalized_by_period = {}

        # Process every financial metric independently.
        for metric_name, concepts in self.CONCEPT_MAPPING.items():

            facts = self._get_annual_facts(
                company_facts,
                concepts,
            )

            selected_facts = self._select_latest_annual_facts(
                facts
            )

            for fact in selected_facts:

                period_key = (
                    fact["fy"],
                    fact["start"],
                    fact["end"],
                )

                if period_key not in normalized_by_period:
                    normalized_by_period[period_key] = {
                        "facts": {},
                        "metadata": {},
                        "warnings": [],
                    }

                value = self._to_decimal(fact.get("val"))

                metric = FinancialMetric(
                    value=value,
                    unit=MetricUnit.CURRENCY,
                    currency=self.currency,
                    status=(
                        MetricStatus.REPORTED
                        if value is not None
                        else MetricStatus.MISSING
                    ),
                    source_tag=fact["_concept"],
                )

                normalized_by_period[period_key]["facts"][
                    metric_name
                ] = metric

                normalized_by_period[period_key]["metadata"][
                    metric_name
                ] = fact

                if value is None:
                    normalized_by_period[period_key]["warnings"].append(
                        f"Invalid or missing numeric value for {metric_name}."
                    )

        statements = []

        for period_key, data in normalized_by_period.items():

            fiscal_year, start, end = period_key

            period_start = self._parse_date(start)
            period_end = self._parse_date(end)

            metrics = data["facts"]
            metadata_facts = data["metadata"]

            # Explicitly represent metrics not found in SEC facts.
            for metric_name in self.CONCEPT_MAPPING:

                if metric_name not in metrics:
                    metrics[metric_name] = FinancialMetric(
                        value=None,
                        unit=MetricUnit.CURRENCY,
                        currency=self.currency,
                        status=MetricStatus.MISSING,
                    )

            latest_fact = max(
                metadata_facts.values(),
                key=lambda fact: (
                    fact["filed"],
                    fact.get("accn") or "",
                ),
            )

            missing_fields = [
                name
                for name, metric in metrics.items()
                if metric.status == MetricStatus.MISSING
            ]

            statements.append(
                FinancialStatement(
                    ticker=ticker.upper().strip(),
                    period=FinancialPeriod(
                        period_type=PeriodType.ANNUAL,
                        fiscal_year=fiscal_year,
                        period_start=period_start,
                        period_end=period_end,
                    ),
                    currency=self.currency,
                    metrics=metrics,
                    source=DataSourceMetadata(
                        provider="sec_edgar",
                        retrieved_at=retrieved_at,
                        filing_date=self._parse_date(
                            latest_fact["filed"]
                        ),
                        accession_number=latest_fact.get("accn"),
                    ),
                    data_quality=DataQualityReport(
                        warnings=data["warnings"],
                        missing_fields=missing_fields,
                    ),
                )
            )

        statements.sort(
            key=lambda statement: statement.period.period_end,
            reverse=True,
        )

        return statements[:limit]
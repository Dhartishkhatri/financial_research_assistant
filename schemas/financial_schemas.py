
from enum import Enum


class PeriodType(str, Enum):
    ANNUAL = "annual"
    QUARTERLY = "quarterly"


class MetricUnit(str, Enum):
    CURRENCY = "currency"
    SHARES = "shares"
    PER_SHARE = "per_share"
    RATIO = "ratio"
    PERCENTAGE = "percentage"
    COUNT = "count"


class MetricStatus(str, Enum):
    REPORTED = "reported"
    MISSING = "missing"
    ESTIMATED = "estimated"


from decimal import Decimal
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class FinancialMetric(BaseModel):
    value: Optional[Decimal] = None

    unit: MetricUnit

    currency: Optional[str] = None

    status: MetricStatus = MetricStatus.REPORTED

    source_tag: Optional[str] = None

    @model_validator(mode="after")
    def validate_metric(self):

        if self.status == MetricStatus.MISSING and self.value is not None:
            raise ValueError(
                "Missing metric cannot have a numeric value"
            )

        if self.status == MetricStatus.REPORTED and self.value is None:
            raise ValueError(
                "Reported metric must have a value"
            )

        if self.unit == MetricUnit.CURRENCY and self.currency is None:
            raise ValueError(
                "Currency is required for currency metrics"
            )

        if self.unit != MetricUnit.CURRENCY and self.currency is not None:
            raise ValueError(
                "Currency should only be provided for currency metrics"
            )

        return self

from datetime import date
from pydantic import BaseModel, Field, model_validator


class FinancialPeriod(BaseModel):
    period_type: PeriodType
    fiscal_year: int = Field(ge=1900, le=2100)
    period_start: date | None = None
    period_end: date

    @model_validator(mode="after")
    def validate_period(self):
        if (
            self.period_start is not None
            and self.period_start >= self.period_end
        ):
            raise ValueError(
                "period_start must be earlier than period_end"
            )

        return self

from datetime import datetime, timezone


class DataSourceMetadata(BaseModel):
    provider: str

    retrieved_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    source_url: Optional[str] = None

    filing_date: Optional[date] = None

    accession_number: Optional[str] = None


class DataQualityReport(BaseModel):
    missing_fields: list[str] = Field(default_factory=list)

    warnings: list[str] = Field(default_factory=list)

    validation_errors: list[str] = Field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.validation_errors) == 0


class FinancialStatement(BaseModel):
    ticker: str

    period: FinancialPeriod

    currency: str = "USD"

    metrics: dict[str, FinancialMetric]

    source: DataSourceMetadata

    data_quality: DataQualityReport = Field(
        default_factory=DataQualityReport
    )

    @model_validator(mode="after")
    def validate_ticker(self):

        self.ticker = self.ticker.strip().upper()

        if not self.ticker:
            raise ValueError("Ticker cannot be empty")

        return self


class CompanyProfile(BaseModel):
    ticker: str

    company_name: str

    exchange: Optional[str] = None

    sector: Optional[str] = None

    industry: Optional[str] = None

    currency: str = "USD"

    country: str = "US"

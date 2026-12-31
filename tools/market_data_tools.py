
from langchain.tools import tool

from services.market_data_service import (
    MarketDataService,
    MarketDataServiceError,
)


# Create one shared service instance.
market_data_service = MarketDataService()


@tool
def get_company_profile(ticker: str) -> dict:
    """
    Retrieve a company's profile using its US stock ticker.

    Returns company name, exchange, sector, industry,
    currency, and country.
    """

    try:
        profile = market_data_service.get_company_profile(ticker)

        return profile.model_dump(mode="json")

    except MarketDataServiceError as exc:
        return {
            "error": str(exc),
            "ticker": ticker,
        }


@tool
def get_annual_financials(ticker: str) -> list[dict]:
    """
    Retrieve annual income statements for a US-listed company.

    Returns reporting periods, financial metrics, currency,
    source metadata, and data quality information.
    """

    try:
        statements = (
            market_data_service.get_annual_income_statements(ticker)
        )

        return [
            statement.model_dump(mode="json")
            for statement in statements
        ]

    except MarketDataServiceError as exc:
        return {
            "error": str(exc),
            "ticker": ticker,
        }

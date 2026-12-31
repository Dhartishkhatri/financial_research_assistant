
from unittest.mock import Mock, patch

from tools.market_data_tools import (
    get_company_profile,
    get_annual_financials,
)


@patch("tools.market_data_tools.market_data_service")
def test_get_company_profile_tool(mock_service):
    mock_profile = Mock()

    mock_profile.model_dump.return_value = {
        "ticker": "AAPL",
        "company_name": "Apple Inc.",
        "currency": "USD",
    }

    mock_service.get_company_profile.return_value = mock_profile

    result = get_company_profile.invoke(
        {"ticker": "AAPL"}
    )

    assert result["ticker"] == "AAPL"
    assert result["company_name"] == "Apple Inc."

    mock_service.get_company_profile.assert_called_once_with(
        "AAPL"
    )


@patch("tools.market_data_tools.market_data_service")
def test_get_annual_financials_tool(mock_service):
    mock_statement = Mock()

    mock_statement.model_dump.return_value = {
        "ticker": "AAPL",
        "metrics": {
            "revenue": {
                "value": "1000",
                "currency": "USD",
            }
        },
    }

    mock_service.get_annual_income_statements.return_value = [
        mock_statement
    ]

    result = get_annual_financials.invoke(
        {"ticker": "AAPL"}
    )

    assert len(result) == 1
    assert result[0]["ticker"] == "AAPL"

    mock_service.get_annual_income_statements.assert_called_once_with(
        "AAPL"
    )


@patch("tools.market_data_tools.market_data_service")
def test_company_profile_tool_handles_errors(mock_service):
    mock_service.get_company_profile.side_effect = (
        Exception("Unexpected failure")
    )

    # The service's documented error is the one the tool catches.
    from services.market_data_service import MarketDataServiceError

    mock_service.get_company_profile.side_effect = (
        MarketDataServiceError("Provider unavailable")
    )

    result = get_company_profile.invoke(
        {"ticker": "AAPL"}
    )

    assert "error" in result
    assert result["ticker"] == "AAPL"

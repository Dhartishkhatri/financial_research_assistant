
import yfinance as yf
import pandas as pd

from langchain.tools import tool


@tool
def get_stock_information(ticker: str) -> dict:
    """
    Retrieve stock price and company information.

    Args:
        ticker: Stock ticker symbol, such as NVDA or MSFT.

    Returns:
        Company information and market data.
    """

    try:
        stock = yf.Ticker(ticker.upper())
        info = stock.info

        if not info or not info.get("shortName"):
            return {
                "error": f"Unable to retrieve company information for {ticker}"
            }

        return {
            "ticker": ticker.upper(),
            "company_name": info.get("longName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "current_price": info.get("currentPrice"),
            "currency": info.get("currency"),
            "market_cap": info.get("marketCap"),
            "website": info.get("website"),
            "data_source": "Yahoo Finance via yfinance"
        }

    except Exception as e:
        return {
            "error": f"Stock information retrieval failed: {str(e)}"
        }



@tool
def get_financial_statements(ticker: str) -> dict:
    """
    Retrieve the latest available annual income statement
    for a company.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        Annual revenue, gross profit, operating income,
        and net income for available financial periods.
    """

    try:
        stock = yf.Ticker(ticker.upper())

        income_statement = stock.income_stmt

        if income_statement is None or income_statement.empty:
            return {
                "error": f"No annual income statement found for {ticker}"
            }

        metrics = [
            "Total Revenue",
            "Gross Profit",
            "Operating Income",
            "Net Income"
        ]

        result = []

        # Columns represent financial reporting periods.
        # Sort newest first.
        periods = sorted(
            income_statement.columns,
            reverse=True
        )[:4]

        for period in periods:

            financial_year = {
                "period_end": str(pd.Timestamp(period).date())
            }

            for metric in metrics:

                if metric in income_statement.index:

                    value = income_statement.loc[metric, period]

                    if pd.notna(value):
                        financial_year[metric] = float(value)

            result.append(financial_year)

        return {
            "ticker": ticker.upper(),
            "period_type": "Annual",
            "currency_note": "Values are generally reported in the company's reporting currency; verify with the company filing.",
            "financial_data": result,
            "data_source": "Yahoo Finance via yfinance"
        }

    except Exception as e:
        return {
            "error": f"Financial statement retrieval failed: {str(e)}"
        }


@tool
def calculate_financial_metrics(
    metric: str,
    current_value: float,
    previous_value: float
) -> dict:
    """
    Calculate financial growth or margin metrics.

    Args:
        metric: Either revenue_growth or profit_growth.
        current_value: Current period financial value.
        previous_value: Previous period financial value.

    Returns:
        Calculated percentage and interpretation.
    """

    if previous_value == 0:
        return {"error": "Previous value cannot be zero."}

    if metric not in ["revenue_growth", "profit_growth"]:
        return {
            "error": "Unsupported metric. Use revenue_growth or profit_growth."
        }

    percentage = (
        (current_value - previous_value)
        / abs(previous_value)
    ) * 100

    return {
        "metric": metric,
        "current_value": current_value,
        "previous_value": previous_value,
        "growth_percentage": round(percentage, 2)
    }

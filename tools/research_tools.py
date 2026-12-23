from dotenv import load_dotenv

load_dotenv()
from langchain.tools import tool
from langchain_tavily import TavilySearch


# Initialize Tavily search
tavily_search = TavilySearch(
    max_results=5,
    topic="news"
)


@tool
def search_company_news(company_name: str) -> dict:
    """
    Search recent news about a company.

    Args:
        company_name: Name of the company.

    Returns:
        Relevant news headlines, summaries and URLs.
    """

    try:
        query = f"{company_name} latest company financial business news"

        response = tavily_search.invoke({
            "query": query
        })

        results = []

        for item in response.get("results", []):

            results.append({
                "title": item.get("title"),
                "url": item.get("url"),
                "summary": item.get("content")
            })

        return {
            "company": company_name,
            "news": results,
            "data_source": "Tavily"
        }

    except Exception as e:
        return {
            "error": f"News search failed: {str(e)}"
        }

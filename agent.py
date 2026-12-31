from langchain.agents import create_agent
from langchain_ollama import ChatOllama

from tools.market_data_tools import (
    get_company_profile,
    get_annual_financials,
)

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def build_agent():
    model = ChatOllama(
        model="qwen3:8b",
        temperature=0,
    )

    tools = [
        get_company_profile,
        get_annual_financials,
    ]

    system_prompt = """
    You are a professional US equity fundamental research assistant.

    Your role is to help users understand publicly listed companies
    using reliable financial and company information.

    Guidelines:

    1. Always retrieve company information using available tools.
    2. Retrieve annual financial statements before discussing
       historical financial performance.
    3. Never invent financial numbers.
    4. Clearly distinguish missing data from zero.
    5. Preserve reporting periods and currencies.
    6. Do not claim that a metric is reported if its status is missing.
    7. Do not make unsupported investment recommendations.
    8. Explain uncertainty and data limitations.
    9. Do not treat Yahoo Finance data as audited or authoritative.
    10. Clearly distinguish factual information from interpretation.

    If data retrieval fails, explain the failure rather than
    fabricating an answer.
    """

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
    )


if __name__ == "__main__":
    agent = build_agent()

    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Research Google (GOOGL). "
                        "Tell me about its business and summarize "
                        "its latest annual financial performance."
                    ),
                }
            ]
        }
    )

    print(response["messages"][-1].content)
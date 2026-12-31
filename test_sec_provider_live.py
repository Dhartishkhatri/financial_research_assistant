import os

from dotenv import load_dotenv

from providers.sec_provider import SECProvider

load_dotenv()

sec_provider = SECProvider(
    user_agent=os.environ["SEC_USER_AGENT"]
)

cik = sec_provider.get_company_cik("AAPL")

print("Apple CIK:", cik)

facts = sec_provider.get_company_facts("AAPL")

print("Company:", facts["entityName"])
print("Available taxonomies:", list(facts["facts"].keys()))
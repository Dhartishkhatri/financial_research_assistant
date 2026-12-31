import os
from dotenv import load_dotenv

from providers.sec_provider import SECProvider
from ingestion.sec_filing_downloader import SECFilingDownloader
from ingestion.sec_filing_parser import SECFilingParser
from ingestion.filing_chunker import FilingChunker
load_dotenv()

user_agent = os.environ["SEC_USER_AGENT"]

sec_provider = SECProvider(user_agent=user_agent)

downloader = SECFilingDownloader(
    sec_provider=sec_provider,
    user_agent=user_agent,
)

# Retrieve recent Apple 10-K filings
filings = downloader.get_company_filings(
    ticker="AAPL",
    forms=["10-K"],
    limit=10,
)

# Find the exact filing using its accession number
target_accession = "0000320193-26-000026"

filing = next(
    (
        item for item in filings
        if item.accession_number == target_accession
    ),
    None,
)

if filing is None:
    raise ValueError("Requested filing was not found.")

# Attach the existing local file path
filing = filing.model_copy(
    update={
        "local_path": (
            r"C:\Users\Test\Desktop\financial_research_assistant"
            r"\data\filings\AAPL\0000320193-26-000026"
            r"\aapl-20260926.htm"
        )
    }
)

# Parse the filing
parser = SECFilingParser()
parsed = parser.parse_filing(filing)

print("Ticker:", parsed.ticker)
print("Filing date:", parsed.filing_date)
print("Report date:", parsed.report_date)
print("Sections:", len(parsed.sections))

for section in parsed.sections:
    print(
        section.item_number,
        section.title,
        "Characters:",
        len(section.content),
    )
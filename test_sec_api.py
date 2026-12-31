import os
from dotenv import load_dotenv

from providers.sec_provider import SECProvider
from ingestion.sec_filing_downloader import SECFilingDownloader

load_dotenv()

sec_provider = SECProvider(
    user_agent=os.environ["SEC_USER_AGENT"]
)

downloader = SECFilingDownloader(
    sec_provider=sec_provider,
    user_agent=os.environ["SEC_USER_AGENT"],
)

# Retrieve Apple's annual filings.
filings = downloader.get_company_filings(
    ticker="AAPL",
    forms=["10-K"],
    limit=3,
)

for filing in filings:
    print(
        filing.form,
        filing.filing_date,
        filing.report_date,
        filing.accession_number,
    )

# Download the latest annual filing.
if filings:
    downloaded = downloader.download_filing(filings[0])
    print("Downloaded:", downloaded.local_path)
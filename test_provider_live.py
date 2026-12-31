from providers.yfinance_provider import YFinanceProvider

provider = YFinanceProvider()

# Test company information
info = provider.get_company_info("MSFT")

print("\nCOMPANY INFORMATION")
print("-------------------")
print("Company:", info.get("longName"))
print("Sector:", info.get("sector"))
print("Market Cap:", info.get("marketCap"))

# Test annual income statement
statement = provider.get_annual_income_statement("MSFT")

print("\nANNUAL INCOME STATEMENT")
print("-----------------------")
print(statement.head())
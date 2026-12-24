import json
from datetime import date
from pprint import pprint

from dotenv import load_dotenv
from src.database import get_supabase_client, save_results_to_supabase
from src.settings import SUPABASE_TABLE_NAME

load_dotenv()

# Sample portfolio optimisation results
test_result = {
    "date": date.today(),

    "predictions": {
        "TEST_AAPL": 195.50,
        "TEST_MSFT": 425.75,
        "TEST_NVDA": 140.25,
        "TEST_AMZN": 215.80,
        "TEST_GOOG": 185.40,
    },

    "predicted_returns": {
        "TEST_AAPL": 0.035,
        "TEST_MSFT": 0.042,
        "TEST_NVDA": 0.065,
        "TEST_AMZN": 0.028,
        "TEST_GOOG": 0.031,
    },

    "weights": {
        "TEST_AAPL": 0.20,
        "TEST_MSFT": 0.25,
        "TEST_NVDA": 0.30,
        "TEST_AMZN": 0.15,
        "TEST_GOOG": 0.10,
    },

    "actual_prices_last_month": {
        "TEST_AAPL": [188.2, 189.5, 191.0, 190.8, 195.0],
        "TEST_MSFT": [410.5, 412.0, 415.5, 419.0, 422.3],
        "TEST_NVDA": [125.0, 128.5, 130.0, 135.2, 138.0],
        "TEST_AMZN": [208.0, 209.5, 211.0, 212.5, 214.0],
        "TEST_GOOG": [178.0, 180.0, 181.5, 183.0, 184.5],
    },
}

# Insert records into Supabase
print("=" * 60)
print("SUPABASE INTEGRATION TEST")
print("=" * 60)

print("\n1. INSERTING PORTFOLIO RESULTS")

save_results_to_supabase(test_result)

print("Successfully inserted portfolio results!")

# Retrieve inserted records
print("\n2. RETRIEVING INSERTED RECORDS")

supabase = get_supabase_client()

tickers = list(test_result["predictions"].keys())

response = (
    supabase.table(SUPABASE_TABLE_NAME)
    .select("*")
    .in_("ticker", tickers)
    .order("created_at", desc=True)
    .limit(len(tickers))
    .execute()
)

records = response.data

print(f"Records retrieved: {len(records)}")

# Display complete database records
print("\n3. DATABASE RECORDS")

for record in records:
    print("\n" + "-" * 60)
    print(f"Ticker: {record['ticker']}")
    print(f"Record ID: {record['id']}")
    print(f"Created At: {record['created_at']}")
    print(f"Optimisation Date: {record['as_of_date']}")
    print(f"Predicted Price: ${record['predicted_price']:.2f}")
    print(f"Predicted Return: {record['predicted_return']:.2%}")
    print(f"Portfolio Weight: {record['portfolio_weight']:.2%}")
    print("Historical Prices:")
    pprint(record["actual_prices_last_month"])

# Portfolio summary
print("\n" + "=" * 60)
print("4. PORTFOLIO SUMMARY")
print("=" * 60)

print(f"Total stocks: {len(records)}")

total_weight = sum(r["portfolio_weight"] for r in records)
print(f"Total portfolio allocation: {total_weight:.2%}")

weighted_return = sum(
    r["predicted_return"] * r["portfolio_weight"]
    for r in records
)

print(f"Weighted predicted return: {weighted_return:.2%}")

print("\nIntegration test completed successfully!")
print("=" * 60)
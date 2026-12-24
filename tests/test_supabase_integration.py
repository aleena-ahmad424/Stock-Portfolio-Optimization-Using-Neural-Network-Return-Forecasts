from datetime import date
from dotenv import load_dotenv
from src.database import save_results_to_supabase

load_dotenv()

test_result = {
    "date": date.today(),
    "predictions": {"SUPABASE_TEST": 100.0},
    "predicted_returns": {"SUPABASE_TEST": 0.05},
    "weights": {"SUPABASE_TEST": 1.0},
    "actual_prices_last_month": {
        "SUPABASE_TEST": [98.0, 99.0]
    }
}

save_results_to_supabase(test_result)

print("Integration test completed!")
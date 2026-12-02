import os
import pandas as pd

CSV_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "Occupation", "Gender", "NumberOfPersonVisiting", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "OwnCar",
    "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
    "PitchSatisfactionScore", "ProductPitched", "NumberOfFollowups",
    "DurationOfPitch",
]


def register_data():
    # Load the raw dataset that lives inside the GitHub repo
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Dataset not found at expected path: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print("--- Dataset Loaded Successfully ---")
    print(f"Total Records: {df.shape[0]}")
    print(f"Total Features: {df.shape[1]}")

    # Validate that every expected column is present. Fail the pipeline if not.
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")
    print("Validation Passed: All expected columns are present.")

    # Short summary: class balance and missing values
    print("\n--- Target distribution (ProdTaken) ---")
    print(df[TARGET].value_counts())
    print("\n--- Missing values per column (handled later in the pipeline) ---")
    print(df.isna().sum()[df.isna().sum() > 0])

    print("\n--- Dataset Info Summary ---")
    df.info()


if __name__ == "__main__":
    register_data()

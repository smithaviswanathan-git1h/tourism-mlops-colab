import os
import pandas as pd
from sklearn.model_selection import train_test_split

CSV_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"


def clean_data(df):
    # Data cleaning shared by the dev notebook and the pipeline.
    df = df.copy()

    # 1. Drop identifier / index columns - they carry no predictive signal
    df = df.drop(columns=[c for c in ["CustomerID", "Unnamed: 0"] if c in df.columns])

    # 2. Remove stray whitespace in text columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    # 3. Fix inconsistent category labels in the raw data.
    #    The Streamlit app sends the cleaned labels, so training and serving match.
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    if "TypeofContact" in df.columns:
        df["TypeofContact"] = df["TypeofContact"].replace({"Self Enquiry": "Self Inquiry"})

    # 4. A row without a target cannot be used for supervised learning
    df = df.dropna(subset=[TARGET])

    # NOTE: missing feature values (Age, MonthlyIncome, DurationOfPitch, ...) are NOT
    # filled here. They are imputed inside the model pipeline (see train.py) so the
    # imputer is fitted on training data only and the deployed model handles missing
    # inputs the same way.
    return df


def prepare_data():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Dataset not found at expected path: {CSV_PATH}")

    df = clean_data(pd.read_csv(CSV_PATH))

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    # stratify=y keeps the (imbalanced) purchase ratio the same in both splits
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Saved in the repo root; the workflow uploads them as an artifact for the next job
    Xtrain.to_csv("Xtrain.csv", index=False)
    Xtest.to_csv("Xtest.csv", index=False)
    ytrain.to_csv("ytrain.csv", index=False)
    ytest.to_csv("ytest.csv", index=False)

    print("--- Data Preparation Complete ---")
    print(f"Train features shape: {Xtrain.shape}")
    print(f"Test features shape:  {Xtest.shape}")
    print(f"Purchase rate - train: {ytrain.mean():.3f}, test: {ytest.mean():.3f}")


if __name__ == "__main__":
    prepare_data()

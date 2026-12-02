import os
import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# In GitHub Actions the workflow starts an MLflow server on localhost:5000
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "Tourism_Package_Prediction"
MODEL_PATH = "tourism_project/deployment/best_model.joblib"

NUMERIC_FEATURES = [
    "Age", "CityTier", "NumberOfPersonVisiting", "PreferredPropertyStar",
    "NumberOfTrips", "Passport", "OwnCar", "NumberOfChildrenVisiting",
    "MonthlyIncome", "PitchSatisfactionScore", "NumberOfFollowups",
    "DurationOfPitch",
]
CATEGORICAL_FEATURES = [
    "TypeofContact", "Occupation", "Gender", "MaritalStatus",
    "Designation", "ProductPitched",
]

# Same cut-off used to evaluate here and by the app's model.predict() (0.5),
# so the reported metrics match what the deployed app will do.
CLASSIFICATION_THRESHOLD = 0.5


def build_pipeline(scale_pos_weight):
    # Impute missing values, scale numeric columns, one-hot-encode categorical columns
    numeric_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical_pipe = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    preprocessor = make_column_transformer(
        (numeric_pipe, NUMERIC_FEATURES),
        (categorical_pipe, CATEGORICAL_FEATURES),
    )
    # scale_pos_weight handles the class imbalance (far fewer buyers than non-buyers)
    xgb_model = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight, eval_metric="logloss", random_state=42
    )
    return make_pipeline(preprocessor, xgb_model)


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= CLASSIFICATION_THRESHOLD).astype(int)
    report = classification_report(y, pred, output_dict=True, zero_division=0)
    return report, pred, roc_auc_score(y, proba)


def train_model():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Splits produced by the data-prep job (downloaded as a workflow artifact)
    Xtrain = pd.read_csv("Xtrain.csv")
    Xtest = pd.read_csv("Xtest.csv")
    ytrain = pd.read_csv("ytrain.csv").squeeze()
    ytest = pd.read_csv("ytest.csv").squeeze()

    class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]
    model_pipeline = build_pipeline(class_weight)

    # Small grid so the pipeline runs quickly on GitHub Actions.
    # Widen it for a more thorough search.
    param_grid = {
        "xgbclassifier__n_estimators": [100, 200],
        "xgbclassifier__max_depth": [3, 5],
        "xgbclassifier__learning_rate": [0.05, 0.1],
    }

    with mlflow.start_run():
        grid_search = GridSearchCV(model_pipeline, param_grid, cv=5, scoring="f1", n_jobs=-1)
        grid_search.fit(Xtrain, ytrain)

        # Log every parameter combination as its own nested run
        results = grid_search.cv_results_
        for i in range(len(results["params"])):
            with mlflow.start_run(nested=True):
                mlflow.log_params(results["params"][i])
                mlflow.log_metric("mean_test_score", results["mean_test_score"][i])
                mlflow.log_metric("std_test_score", results["std_test_score"][i])

        # Log the best parameters in the parent run
        mlflow.log_params(grid_search.best_params_)
        best_model = grid_search.best_estimator_
        print("Best params:", grid_search.best_params_)

        train_report, _, train_auc = evaluate(best_model, Xtrain, ytrain)
        test_report, test_pred, test_auc = evaluate(best_model, Xtest, ytest)
        print(classification_report(ytest, test_pred, zero_division=0))

        mlflow.log_metrics({
            "train_accuracy": train_report["accuracy"],
            "train_precision": train_report["1"]["precision"],
            "train_recall": train_report["1"]["recall"],
            "train_f1-score": train_report["1"]["f1-score"],
            "train_roc_auc": train_auc,
            "test_accuracy": test_report["accuracy"],
            "test_precision": test_report["1"]["precision"],
            "test_recall": test_report["1"]["recall"],
            "test_f1-score": test_report["1"]["f1-score"],
            "test_roc_auc": test_auc,
        })

        # Save next to app.py so Streamlit can load it, and log it to MLflow too
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(best_model, MODEL_PATH)
        mlflow.log_artifact(MODEL_PATH, artifact_path="model")
        print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()

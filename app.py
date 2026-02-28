from __future__ import annotations

from pathlib import Path
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if "Loan_Status" not in df.columns:
        raise ValueError("Target column 'Loan_Status' not found in dataset.")

    # Fill missing values with mode for each column.
    df = df.copy()
    df.fillna(df.mode().iloc[0], inplace=True)

    # Loan_ID is an identifier and should not be used as a feature.
    if "Loan_ID" in df.columns:
        df = df.drop(columns=["Loan_ID"])

    # Encode categorical columns.
    for column in df.select_dtypes(include=["object"]).columns:
        encoder = LabelEncoder()
        df[column] = encoder.fit_transform(df[column])

    x = df.drop(columns=["Loan_Status"])
    y = df["Loan_Status"]
    return x, y


def train_models(x: pd.DataFrame, y: pd.Series) -> dict[str, object]:
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    models: dict[str, object] = {
        "logistic_regression": LogisticRegression(
            solver="liblinear", max_iter=1000, random_state=42
        ),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }

    for name, model in models.items():
        model.fit(x_train, y_train)
        preds = model.predict(x_test)
        print(f"{name} accuracy: {accuracy_score(y_test, preds):.4f}")
        print(classification_report(y_test, preds))

    return models


def save_model(model: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(model, f)


def main() -> None:
    data_path = Path("data/loan_data.csv")
    model_path = Path("model/model.pkl")

    df = load_data(data_path)
    x, y = preprocess(df)
    models = train_models(x, y)
    save_model(models["random_forest"], model_path)

    print(f"Saved trained model to: {model_path}")


if __name__ == "__main__":
    main()

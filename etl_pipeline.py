#!/usr/bin/env python3
"""ETL pipeline example using pandas and scikit-learn.

This script automates loading, preprocessing, transforming, splitting,
and exporting tabular data. If no input CSV is provided, it will
generate a sample dataset with numeric and categorical columns.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def generate_sample_data(n_rows: int = 200, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 70, size=n_rows),
            "salary": np.round(rng.normal(60000, 15000, size=n_rows), 2),
            "department": rng.choice(["Sales", "Engineering", "HR", "Marketing"], size=n_rows),
            "experience_years": rng.integers(0, 30, size=n_rows),
            "education_level": rng.choice(["High School", "Bachelors", "Masters", "PhD"], size=n_rows),
            "target": rng.choice([0, 1], size=n_rows, p=[0.45, 0.55]),
        }
    )

    # Introduce some missing values for realistic preprocessing examples.
    for col in ["salary", "department", "experience_years", "education_level"]:
        missing_mask = rng.random(n_rows) < 0.08
        df.loc[missing_mask, col] = np.nan

    return df


def load_data(input_path: Path | None = None) -> pd.DataFrame:
    if input_path is not None and input_path.exists():
        df = pd.read_csv(input_path)
        print(f"Loaded data from {input_path} with shape {df.shape}.")
        return df

    print("No input CSV found. Generating a sample dataset.")
    return generate_sample_data()


def build_preprocessing_pipeline(df: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    if "target" not in df.columns:
        raise ValueError("Expected a 'target' column for supervised ETL pipeline.")

    numeric_cols = df.select_dtypes(include=["number"]).columns.drop("target").tolist()
    categorical_cols = df.select_dtypes(include="string").columns.tolist()

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )

    return preprocessor, numeric_cols, categorical_cols


def preprocess_and_transform(df: pd.DataFrame, preprocessor: ColumnTransformer) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=["target"]).copy()
    y = df["target"].copy()

    X_transformed = preprocessor.fit_transform(X)
    feature_names = preprocessor.get_feature_names_out()
    transformed_df = pd.DataFrame(X_transformed, columns=feature_names, index=df.index)

    return transformed_df, y


def split_data(
    feature_df: pd.DataFrame,
    target_series: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        feature_df,
        target_series,
        test_size=test_size,
        random_state=random_state,
        stratify=target_series,
    )


def save_data(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved data to {path}")


def run_pipeline(input_path: Path | None, output_dir: Path, test_size: float, random_state: int) -> None:
    df = load_data(input_path)
    preprocessor, numeric_cols, categorical_cols = build_preprocessing_pipeline(df)
    X_processed, y = preprocess_and_transform(df, preprocessor)

    X_train, X_test, y_train, y_test = split_data(X_processed, y, test_size=test_size, random_state=random_state)

    train_df = X_train.copy()
    train_df["target"] = y_train.values
    test_df = X_test.copy()
    test_df["target"] = y_test.values

    save_data(train_df, output_dir / "train_data.csv")
    save_data(test_df, output_dir / "test_data.csv")

    print("ETL pipeline finished successfully.")
    print(f"Numeric columns: {numeric_cols}")
    print(f"Categorical columns: {categorical_cols}")
    print(f"Processed train shape: {train_df.shape}")
    print(f"Processed test shape: {test_df.shape}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ETL pipeline for tabular data.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to an input CSV file. If omitted, a synthetic sample dataset will be generated.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory where processed CSV files will be written.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of data to reserve for the test set.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used for dataset generation and split reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(args.input, args.output_dir, args.test_size, args.random_state)


if __name__ == "__main__":
    main()

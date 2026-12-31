
# src/preprocessing.py

import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# =====================================================
# 1. KHAI BAO CAC NHOM THUOC TINH
# =====================================================

CATEGORICAL_COLS = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation"
]

BINARY_COLS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International"
]

ORDINAL_COLS = [
    "Application order"
]

NUMERICAL_COLS = [
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",

    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",

    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",

    "Unemployment rate",
    "Inflation rate",
    "GDP"
]


# =====================================================
# 2. DOC DATASET
# =====================================================

def load_data():

    project_root = Path(__file__).resolve().parents[1]

    data_path = project_root / "data" / "dataset.csv"

    df = pd.read_csv(data_path, sep=";", encoding="utf-8-sig")

    df.columns = df.columns.str.strip()

    return df


# =====================================================
# 3. TACH X VA y
# =====================================================

def split_features_target(df):

    feature_cols = (
        CATEGORICAL_COLS
        + BINARY_COLS
        + ORDINAL_COLS
        + NUMERICAL_COLS
    )

    target_col = "Target"

    missing_cols = [
        col for col in feature_cols + [target_col]
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Thieu cot: {missing_cols}"
        )

    X = df[feature_cols].copy()

    y = df[target_col].copy()

    return X, y


# =====================================================
# 4. CHIA TRAIN / TEST
# =====================================================

def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.2,

        random_state=42,

        stratify=y

    )

    return X_train, X_test, y_train, y_test


# =====================================================
# 5. PREPROCESSOR CHO MLP
# =====================================================

def create_mlp_preprocessor():

    return ColumnTransformer(

        transformers=[

            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_COLS
            ),

            (
                "numerical",
                StandardScaler(),
                NUMERICAL_COLS + ORDINAL_COLS
            ),

            (
                "binary",
                "passthrough",
                BINARY_COLS
            )

        ],

        remainder="drop"

    )


# =====================================================
# 6. PREPROCESSOR CHO DECISION TREE
# =====================================================

def create_dt_preprocessor():

    return ColumnTransformer(

        transformers=[

            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_COLS
            ),

            (
                "numerical",
                "passthrough",
                NUMERICAL_COLS + ORDINAL_COLS
            ),

            (
                "binary",
                "passthrough",
                BINARY_COLS
            )

        ],

        remainder="drop"

    )


# =====================================================
# 7. CHUAN BI DU LIEU CHO HAI MO HINH
# =====================================================

def prepare_data():

    # Doc dataset
    df = load_data()

    # Tach X va y
    X, y = split_features_target(df)

    # Chia Train va Test
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Tao hai bo tien xu ly
    mlp_preprocessor = create_mlp_preprocessor()

    dt_preprocessor = create_dt_preprocessor()

    # MLP: Encoding + Scaling
    X_train_mlp = mlp_preprocessor.fit_transform(X_train)

    X_test_mlp = mlp_preprocessor.transform(X_test)

    # Decision Tree: Encoding, khong Scaling
    X_train_dt = dt_preprocessor.fit_transform(X_train)

    X_test_dt = dt_preprocessor.transform(X_test)

    return {

        "X_train_mlp": X_train_mlp,
        "X_test_mlp": X_test_mlp,

        "X_train_dt": X_train_dt,
        "X_test_dt": X_test_dt,

        "y_train": y_train,
        "y_test": y_test,

        "mlp_preprocessor": mlp_preprocessor,
        "dt_preprocessor": dt_preprocessor

    }


# =====================================================
# 8. KIEM TRA KET QUA
# =====================================================

if __name__ == "__main__":

    data = prepare_data()

    print("===== TRAIN TEST SPLIT =====")

    print("\nMLP:")
    print("Train:", data["X_train_mlp"].shape)
    print("Test:", data["X_test_mlp"].shape)

    print("\nDecision Tree:")
    print("Train:", data["X_train_dt"].shape)
    print("Test:", data["X_test_dt"].shape)

    print("\nTrain distribution:")
    print(data["y_train"].value_counts(normalize=True))

    print("\nTest distribution:")
    print(data["y_test"].value_counts(normalize=True))

    print("\nTarget Train:")
    print(data["y_train"].value_counts())

    print("\nTarget Test:")
    print(data["y_test"].value_counts())

    print("\nDa hoan thanh chia du lieu va tien xu ly!")

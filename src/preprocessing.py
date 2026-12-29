"""Data preprocessing utilities."""

# src/preprocessing.py

import pandas as pd

from pathlib import Path
from scipy import sparse

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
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
# 2. DOC DU LIEU DATASET
# =====================================================

def load_data():

    project_root = Path(__file__).resolve().parents[1]

    data_path = project_root / "data" / "dataset.csv"

    df = pd.read_csv(data_path, sep=";", encoding="utf-8-sig")

    df.columns = df.columns.str.strip()

    return df


# =====================================================
# 3. TACH DU LIEU X VA NHAN Y
# =====================================================

def split_features_target(df):

    target_col = "Target"

    feature_cols = (
        CATEGORICAL_COLS
        + BINARY_COLS
        + ORDINAL_COLS
        + NUMERICAL_COLS
    )

    missing_cols = [
        col for col in feature_cols + [target_col]
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Thieu cac cot trong dataset: {missing_cols}"
        )

    X = df[feature_cols].copy()

    y = df[target_col].copy()

    return X, y


# =====================================================
# 4. XAY DUNG BO MA HOA
# =====================================================

def create_preprocessor():

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLS
            ),

            (
                "ordinal",
                "passthrough",
                ORDINAL_COLS
            ),

            (
                "binary",
                "passthrough",
                BINARY_COLS
            ),

            (
                "numerical",
                "passthrough",
                NUMERICAL_COLS
            )

        ],

        remainder="drop"

    )

    return preprocessor


# =====================================================
# 5. CHUYEN DU LIEU SAU ENCODING VE DANG DENSE
# =====================================================

def convert_to_dataframe(data, preprocessor):

    if sparse.issparse(data):
        data = data.toarray()

    feature_names = preprocessor.get_feature_names_out()

    return pd.DataFrame(
        data,
        columns=feature_names
    )


# =====================================================
# 6. CHIA TRAIN / TEST VA THUC HIEN ENCODING
# =====================================================

def prepare_data():

    # Doc dataset
    df = load_data()

    # Tach X va y
    X, y = split_features_target(df)

    # Chia Train/Test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Tao bo ma hoa
    preprocessor = create_preprocessor()

    # Fit va Transform tren Train
    X_train_encoded = preprocessor.fit_transform(X_train)

    # Chi Transform tren Test
    X_test_encoded = preprocessor.transform(X_test)

    # Chuyen ve DataFrame
    X_train_encoded = convert_to_dataframe(
        X_train_encoded, preprocessor
    )

    X_test_encoded = convert_to_dataframe(
        X_test_encoded, preprocessor
    )

    return (
        X_train_encoded,
        X_test_encoded,
        y_train,
        y_test,
        preprocessor
    )


# =====================================================
# 7. KIEM TRA KET QUA
# =====================================================

if __name__ == "__main__":

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    ) = prepare_data()

    print("===== KET QUA ENCODING - DU DOAN SAU HK2 =====")

    print("\nTrain:", X_train.shape)
    print("Test:", X_test.shape)

    print("\nTrain labels:")
    print(y_train.value_counts())

    print("\nTest labels:")
    print(y_test.value_counts())

    print("\nSo cot sau Encoding:", X_train.shape[1])

    print("\nCac nhan Target:")
    print(y_train.unique())

    print("\n5 dong du lieu sau Encoding:")
    print(X_train.head())

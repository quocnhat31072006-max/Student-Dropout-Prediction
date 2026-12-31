
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


# ============================================================
# 1. KHAI BÁO CÁC NHÓM THUỘC TÍNH
# ============================================================

TARGET_COL = "Target"

# Các thuộc tính phân loại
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

# Các thuộc tính nhị phân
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

# Thuộc tính thứ bậc
ORDINAL_COLS = [
    "Application order"
]

# Các thuộc tính số liệu ban đầu
BASE_NUMERICAL_COLS = [
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Unemployment rate",
    "Inflation rate",
    "GDP"
]

# Các thuộc tính học kỳ 1
HK1_COLS = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)"
]

# Các thuộc tính học kỳ 2
HK2_COLS = [
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)"
]


# ============================================================
# 2. ĐỌC DỮ LIỆU
# ============================================================

def load_data():

    project_root = Path(__file__).resolve().parents[1]

    data_path = project_root / "data" / "dataset.csv"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Khong tim thay dataset tai: {data_path}"
        )

    # Dataset sử dụng dấu ; để phân cách các cột
    df = pd.read_csv(data_path, sep=";")

    # Loại bỏ khoảng trắng và ký tự BOM trong tên cột
    df.columns = (
        df.columns
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )

    return df


# ============================================================
# 3. LỰA CHỌN THUỘC TÍNH THEO THỜI ĐIỂM DỰ ĐOÁN
# ============================================================

def get_feature_columns(prediction_time):

    if prediction_time == "hk1":

        numerical_cols = (
            BASE_NUMERICAL_COLS + HK1_COLS
        )

    elif prediction_time == "hk2":

        numerical_cols = (
            BASE_NUMERICAL_COLS + HK1_COLS + HK2_COLS
        )

    else:
        raise ValueError(
            "prediction_time phai la 'hk1' hoac 'hk2'"
        )

    feature_cols = (
        CATEGORICAL_COLS
        + BINARY_COLS
        + ORDINAL_COLS
        + numerical_cols
    )

    return feature_cols, numerical_cols


# ============================================================
# 4. TÁCH FEATURES VÀ TARGET
# ============================================================

def split_features_target(df, prediction_time):

    feature_cols, numerical_cols = get_feature_columns(
        prediction_time
    )

    required_cols = feature_cols + [TARGET_COL]

    missing_cols = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Dataset thieu cac cot: {missing_cols}"
        )

    X = df[feature_cols].copy()

    y = df[TARGET_COL].copy()

    return X, y, numerical_cols

def analyze_class_distribution(y, title):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    class_counts = y.value_counts()

    class_percentages = (
        y.value_counts(normalize=True) * 100
    )

    result = pd.DataFrame({
        "So luong": class_counts,
        "Ty le (%)": class_percentages.round(2)
    })

    print(result)

    max_count = class_counts.max()
    min_count = class_counts.min()

    imbalance_ratio = max_count / min_count

    print("\nImbalance Ratio:", round(imbalance_ratio, 2))

    if imbalance_ratio < 1.5:
        print("Nhan xet: Du lieu tuong doi can bang.")

    elif imbalance_ratio < 3:
        print("Nhan xet: Du lieu mat can bang o muc vua.")

    else:
        print("Nhan xet: Du lieu mat can bang dang ke.")

    return result

# ============================================================
# 5. TẠO ONE-HOT ENCODER
# ============================================================

def create_onehot_encoder():

    try:
        # Dành cho Scikit-learn phiên bản mới
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

    except TypeError:
        # Dành cho Scikit-learn phiên bản cũ
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )

    return encoder


# ============================================================
# 6. PREPROCESSOR CHO MLP
# ============================================================

def create_mlp_preprocessor(numerical_cols):

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                create_onehot_encoder(),
                CATEGORICAL_COLS
            ),

            (
                "numerical",
                StandardScaler(),
                numerical_cols + ORDINAL_COLS
            ),

            (
                "binary",
                "passthrough",
                BINARY_COLS
            )
        ],
        remainder="drop"
    )


# ============================================================
# 7. PREPROCESSOR CHO DECISION TREE
# ============================================================

def create_dt_preprocessor(numerical_cols):

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                create_onehot_encoder(),
                CATEGORICAL_COLS
            ),

            (
                "numerical",
                "passthrough",
                numerical_cols + ORDINAL_COLS
            ),

            (
                "binary",
                "passthrough",
                BINARY_COLS
            )
        ],
        remainder="drop"
    )


# ============================================================
# 8. TIỀN XỬ LÝ TẠI MỘT THỜI ĐIỂM
# ============================================================

def prepare_timepoint(
    df,
    prediction_time,
    train_indices,
    test_indices
):

    # Tách dữ liệu đầu vào và nhãn
    X, y, numerical_cols = split_features_target(
        df,
        prediction_time
    )

    # Chia tập Train và Test theo cùng chỉ số
    X_train = X.loc[train_indices]
    X_test = X.loc[test_indices]

    y_train = y.loc[train_indices]
    y_test = y.loc[test_indices]

    # --------------------------------------------------------
    # Tiền xử lý cho MLP
    # --------------------------------------------------------

    mlp_preprocessor = create_mlp_preprocessor(
        numerical_cols
    )

    X_train_mlp = mlp_preprocessor.fit_transform(
        X_train
    )

    X_test_mlp = mlp_preprocessor.transform(
        X_test
    )

    # --------------------------------------------------------
    # Tiền xử lý cho Decision Tree
    # --------------------------------------------------------

    dt_preprocessor = create_dt_preprocessor(
        numerical_cols
    )

    X_train_dt = dt_preprocessor.fit_transform(
        X_train
    )

    X_test_dt = dt_preprocessor.transform(
        X_test
    )

    # --------------------------------------------------------
    # Trả về kết quả
    # --------------------------------------------------------

    return {
        "X_train_mlp": X_train_mlp,
        "X_test_mlp": X_test_mlp,

        "X_train_dt": X_train_dt,
        "X_test_dt": X_test_dt,

        "y_train": y_train,
        "y_test": y_test,

        "mlp_preprocessor": mlp_preprocessor,
        "dt_preprocessor": dt_preprocessor,

        "numerical_cols": numerical_cols
    }


# ============================================================
# 9. TIỀN XỬ LÝ CẢ HAI THỜI ĐIỂM HK1 VÀ HK2
# ============================================================

def prepare_data():

    # Đọc dữ liệu
    df = load_data()

    print("=" * 60)
    print("THONG TIN DATASET")
    print("=" * 60)

    print(f"So dong: {df.shape[0]}")
    print(f"So cot: {df.shape[1]}")

    analyze_class_distribution(
    df[TARGET_COL],
    "PHAN BO TARGET TOAN BO DATASET"
)

    # --------------------------------------------------------
    # Chia Train/Test một lần dùng chung cho HK1 và HK2
    # --------------------------------------------------------

    train_indices, test_indices = train_test_split(
        df.index,
        test_size=0.2,
        random_state=42,
        stratify=df[TARGET_COL]
    )

    analyze_class_distribution(
    df.loc[train_indices, TARGET_COL],
    "PHAN BO TARGET TRONG TAP TRAIN"
    )

    analyze_class_distribution(
    df.loc[test_indices, TARGET_COL],
    "PHAN BO TARGET TRONG TAP TEST"
    )
    # --------------------------------------------------------
    # Tiền xử lý riêng cho từng thời điểm
    # --------------------------------------------------------

    results = {}

    for prediction_time in ["hk1", "hk2"]:

        print("\n" + "=" * 60)
        print(f"TIEN XU LY DU LIEU: {prediction_time.upper()}")
        print("=" * 60)

        results[prediction_time] = prepare_timepoint(
            df=df,
            prediction_time=prediction_time,
            train_indices=train_indices,
            test_indices=test_indices
        )

        current = results[prediction_time]

        print("\nKich thuoc du lieu:")

        print(
            "MLP - Train:",
            current["X_train_mlp"].shape
        )

        print(
            "MLP - Test:",
            current["X_test_mlp"].shape
        )

        print(
            "Decision Tree - Train:",
            current["X_train_dt"].shape
        )

        print(
            "Decision Tree - Test:",
            current["X_test_dt"].shape
        )

        print(
            "So cot dau vao ban dau:",
            len(
                get_feature_columns(prediction_time)[0]
            )
        )

        print(
            "So cot so lieu:",
            len(current["numerical_cols"])
        )

    return results


# ============================================================
# 10. CHẠY CHƯƠNG TRÌNH
# ============================================================

if __name__ == "__main__":

    data = prepare_data()

    # print("\n" + "=" * 60)
    # print("HOAN THANH TIEN XU LY DU LIEU")
    # print("=" * 60)

    # print("\nDa chuan bi xong:")
    # print("- Du lieu du doan sau hoc ky 1")
    # print("- Du lieu du doan sau hoc ky 2")
    # print("- Du lieu cho mo hinh MLP")
    # print("- Du lieu cho mo hinh Decision Tree")

    analyze_class_distribution(data["y_train"], "Tap Train")
    analyze_class_distribution(data["y_test"], "Tap Test")

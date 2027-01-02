import csv
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# Cho phép chạy file trực tiếp trong thư mục src.
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from preprocessing import (
    load_data,
    get_feature_columns,
    create_mlp_preprocessor,
    create_dt_preprocessor,
    CATEGORICAL_COLS,
    BINARY_COLS,
    ORDINAL_COLS,
)

# ============================================================
# CẤU HÌNH
# ============================================================

MLP_CONFIG = {
    "hidden_layer_sizes": (128, 64),
    "activation": "relu",
    "solver": "adam",
    "alpha": 0.001,
    "batch_size": 64,
    "learning_rate_init": 0.001,
    "max_iter": 500,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 20,
    "random_state": 42,
}

DT_PARAM_GRID = {
    "mo_hinh__max_depth": [None, 10, 20, 30],
    "mo_hinh__min_samples_split": [2, 10, 20],
    "mo_hinh__min_samples_leaf": [1, 5, 10],
    "mo_hinh__ccp_alpha": [0.0, 0.0001, 0.001, 0.01],
}

CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]


# ============================================================
# DỮ LIỆU VÀ HUẤN LUYỆN
# ============================================================

@st.cache_data(show_spinner=False)
def get_dataset():
    return load_data()


def prepare_selected_data(df: pd.DataFrame, semester: str):
    feature_cols, numerical_cols = get_feature_columns(semester)
    X = df.loc[:, feature_cols].copy()
    y = df["Target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    return X, y, X_train, X_test, y_train, y_test, numerical_cols


def calculate_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision Macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Recall Macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Macro-F1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
    }


def train_selected_model(algorithm, semester):
    df = get_dataset()
    (
        X,
        y,
        X_train,
        X_test,
        y_train,
        y_test,
        numerical_cols,
    ) = prepare_selected_data(df, semester)

    if algorithm == "MLP":
        preprocessor = create_mlp_preprocessor(numerical_cols)
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)

        model = MLPClassifier(**MLP_CONFIG)
        model.fit(X_train_processed, y_train)

        y_train_pred = model.predict(X_train_processed)
        y_test_pred = model.predict(X_test_processed)

        artifact = {
            "algorithm": "MLP",
            "semester": semester,
            "model": model,
            "preprocessor": preprocessor,
            "feature_columns": list(X.columns),
        }
        details = {
            "Số vòng lặp": int(model.n_iter_),
            "Số đặc trưng sau tiền xử lý": int(X_train_processed.shape[1]),
        }

    else:
        preprocessor = create_dt_preprocessor(numerical_cols)
        pipeline = Pipeline(
            [
                ("tien_xu_ly", preprocessor),
                (
                    "mo_hinh",
                    DecisionTreeClassifier(
                        criterion="gini",
                        random_state=42,
                    ),
                ),
            ]
        )
        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=42,
        )
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=DT_PARAM_GRID,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=True,
            verbose=0,
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_

        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        artifact = {
            "algorithm": "DT",
            "semester": semester,
            "model": model,
            "preprocessor": None,  # Đã nằm bên trong Pipeline.
            "feature_columns": list(X.columns),
        }
        tree = model.named_steps["mo_hinh"]
        details = {
            "CV Macro-F1 tốt nhất": float(search.best_score_),
            "Độ sâu cây": int(tree.get_depth()),
            "Số lá": int(tree.get_n_leaves()),
            "Siêu tham số tốt nhất": search.best_params_,
            "Số cấu hình đã thử": int(len(search.cv_results_["params"])),
        }

    train_metrics = calculate_metrics(y_train, y_train_pred)
    test_metrics = calculate_metrics(y_test, y_test_pred)

    return {
        "artifact": artifact,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "details": details,
        "report": classification_report(
            y_test,
            y_test_pred,
            labels=CLASS_ORDER,
            output_dict=True,
            zero_division=0,
        ),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature_count": len(X.columns),
    }


# ============================================================
# NHẬP LIỆU VÀ KIỂM TRA
# ============================================================

# Thứ tự nhập nhanh cố định theo đúng thứ tự cột người dùng cung cấp.
# Danh sách có 36 đặc trưng; Target là cột thứ 37 và sẽ luôn bị bỏ qua.
QUICK_INPUT_COLUMNS = [
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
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
    "GDP",
]


def parse_quick_input(raw_text: str, feature_columns, df: pd.DataFrame):
    # Nhận 36 đặc trưng hoặc 37 giá trị nếu người dùng dán kèm Target.
    # Target (nếu có) không được sử dụng trong quá trình dự đoán.
    rows = list(csv.reader(io.StringIO(raw_text.strip()), delimiter=";"))
    if len(rows) != 1:
        raise ValueError("Chỉ dán đúng một dòng dữ liệu, không thêm dòng tiêu đề.")

    values = [value.strip() for value in rows[0]]
    if len(values) == len(QUICK_INPUT_COLUMNS) + 1:
        values = values[:-1]  # Bỏ cột Target ở cuối.
    elif len(values) != len(QUICK_INPUT_COLUMNS):
        raise ValueError(
            f"Cần dán đủ 36 giá trị đặc trưng (hoặc 37 giá trị nếu có Target), "
            f"nhưng bạn đã nhập {len(values)}."
        )

    # Ghép giá trị theo thứ tự gốc người dùng cung cấp.
    raw_by_column = dict(zip(QUICK_INPUT_COLUMNS, values))

    # HK1 tự động bỏ 6 trường thuộc HK2; HK2 giữ toàn bộ 36 đặc trưng.
    converted = {}
    for column in feature_columns:
        value = raw_by_column[column]
        if value == "":
            raise ValueError(f"Trường '{column}' đang bị để trống.")

        try:
            numeric_value = pd.to_numeric(value, errors="raise")
        except (ValueError, TypeError):
            raise ValueError(
                f"Giá trị '{value}' ở trường '{column}' không phải số hợp lệ."
            )

        source_dtype = df[column].dtype
        if pd.api.types.is_integer_dtype(source_dtype):
            if not float(numeric_value).is_integer():
                raise ValueError(f"Trường '{column}' cần nhận số nguyên.")
            converted[column] = int(numeric_value)
        else:
            converted[column] = float(numeric_value)

    # Trả về đúng thứ tự feature_columns mà bộ tiền xử lý/mô hình yêu cầu.
    return pd.DataFrame([converted], columns=feature_columns)


def build_manual_form(df: pd.DataFrame, feature_columns):
    values = {}
    st.info(
        f"Nhập đủ {len(feature_columns)} đặc trưng. "
        "Các trường được chia nhóm để dễ thao tác."
    )

    groups = [
        ("Thuộc tính phân loại", CATEGORICAL_COLS),
        ("Thuộc tính nhị phân", BINARY_COLS),
        ("Thuộc tính thứ bậc", ORDINAL_COLS),
        ("Thuộc tính số liệu", [
            col for col in feature_columns
            if col not in CATEGORICAL_COLS + BINARY_COLS + ORDINAL_COLS
        ]),
    ]

    for group_name, columns in groups:
        active_columns = [col for col in columns if col in feature_columns]
        if not active_columns:
            continue

        with st.expander(group_name, expanded=True):
            grid = st.columns(2)
            for index, column in enumerate(active_columns):
                options = sorted(pd.Series(df[column].dropna().unique()).tolist())
                with grid[index % 2]:
                    if column in CATEGORICAL_COLS + BINARY_COLS + ORDINAL_COLS:
                        values[column] = st.selectbox(
                            column,
                            options=options,
                            key=f"manual_{column}",
                        )
                    else:
                        minimum = float(df[column].min())
                        maximum = float(df[column].max())
                        default = float(df[column].median())
                        values[column] = st.number_input(
                            column,
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            key=f"manual_{column}",
                        )

    return pd.DataFrame([values], columns=feature_columns)


# ============================================================
# GIAO DIỆN
# ============================================================

st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Student Dropout Prediction")
st.caption("Dự đoán tình trạng học tập của sinh viên bằng MLP và Decision Tree")

df = get_dataset()

with st.sidebar:
    st.header("Cấu hình dự đoán")
    semester_label = st.radio(
        "Thời điểm dự đoán",
        ["Sau học kỳ 1", "Sau học kỳ 2"],
        index=0,
    )
    semester = "hk1" if semester_label == "Sau học kỳ 1" else "hk2"

    algorithm_label = st.radio(
        "Thuật toán",
        ["MLP", "Decision Tree"],
        index=0,
    )
    algorithm = "MLP" if algorithm_label == "MLP" else "DT"

    st.divider()
    feature_columns, _ = get_feature_columns(semester)
    st.metric("Số đặc trưng đầu vào", len(feature_columns))
    st.caption("Nhãn Target không được đưa vào dữ liệu dự đoán.")

# Khi thay đổi cấu hình, kết quả Train cũ không còn hợp lệ.
current_config = (semester, algorithm)
if st.session_state.get("trained_config") != current_config:
    st.session_state.pop("training_result", None)
    st.session_state.pop("trained_config", None)
    st.session_state.pop("prediction_result", None)

st.subheader("1. Huấn luyện mô hình")
st.write(
    f"Đang chọn **{semester_label}** và "
    f"**{algorithm_label}**. Nhấn nút bên dưới để huấn luyện lại từ đầu."
)

train_col, status_col = st.columns([1, 2])
with train_col:
    start_training = st.button(
        "🚀 Train mô hình",
        type="primary",
        use_container_width=True,
    )

if start_training:
    st.session_state.pop("training_result", None)
    st.session_state.pop("trained_config", None)
    st.session_state.pop("prediction_result", None)

    try:
        with st.spinner(
            "Đang đọc dữ liệu, tiền xử lý và huấn luyện mô hình. "
            "Decision Tree có thể mất nhiều thời gian do GridSearchCV..."
        ):
            result = train_selected_model(algorithm, semester)

        st.session_state["training_result"] = result
        st.session_state["trained_config"] = current_config
        st.success("Huấn luyện hoàn tất! Bạn có thể nhập dữ liệu để dự đoán.")
    except Exception as error:
        st.session_state.pop("training_result", None)
        st.session_state.pop("trained_config", None)
        st.error(f"Huấn luyện thất bại: {error}")

training_result = st.session_state.get("training_result")

if training_result and st.session_state.get("trained_config") == current_config:
    st.success("Mô hình đã sẵn sàng dự đoán.")

    metric_columns = st.columns(4)
    for column, (name, value) in zip(
        metric_columns,
        training_result["test_metrics"].items(),
    ):
        column.metric(name, f"{value:.2%}")

    with st.expander("Chi tiết quá trình huấn luyện", expanded=False):
        st.write(
            f"- Số mẫu Train: {training_result['n_train']}\n"
            f"- Số mẫu Test: {training_result['n_test']}\n"
            f"- Số đặc trưng đầu vào: {training_result['feature_count']}"
        )
        st.json(training_result["details"])

    st.subheader("2. Nhập dữ liệu sinh viên")
    input_method = st.radio(
        "Chọn phương thức nhập",
        ["Nhập thủ công từng trường", "Nhập nhanh bằng dấu ;"],
        horizontal=True,
    )

    if input_method == "Nhập thủ công từng trường":
        with st.form("manual_prediction_form"):
            input_df = build_manual_form(df, feature_columns)
            predict_clicked = st.form_submit_button(
                "🔍 Dự đoán",
                type="primary",
                use_container_width=True,
            )
    else:
        st.caption(
            "Dán 36 giá trị theo đúng thứ tự cột bạn đã cung cấp. "
            "Có thể dán kèm giá trị Target ở cuối (tổng 37 giá trị); "
            "ứng dụng sẽ tự bỏ Target và tự loại 6 trường HK2 khi đang dự đoán HK1."
        )
        raw_input = st.text_area(
            "Dữ liệu phân tách bằng dấu ;",
            height=130,
            placeholder="Giá trị 1;Giá trị 2;Giá trị 3;...",
        )
        predict_clicked = st.button(
            "🔍 Dự đoán",
            type="primary",
            use_container_width=True,
        )
        input_df = None

    if predict_clicked:
        try:
            if input_method == "Nhập nhanh bằng dấu ;":
                input_df = parse_quick_input(
                    raw_input,
                    feature_columns,
                    df,
                )

            if input_df is None or list(input_df.columns) != feature_columns:
                raise ValueError("Dữ liệu đầu vào không khớp danh sách đặc trưng.")

            artifact = training_result["artifact"]
            if artifact["algorithm"] == "MLP":
                X_input = artifact["preprocessor"].transform(input_df)
                prediction = artifact["model"].predict(X_input)[0]
                probabilities = artifact["model"].predict_proba(X_input)[0]
                classes = artifact["model"].classes_
            else:
                prediction = artifact["model"].predict(input_df)[0]
                probabilities = artifact["model"].predict_proba(input_df)[0]
                classes = artifact["model"].named_steps["mo_hinh"].classes_

            st.session_state["prediction_result"] = {
                "prediction": str(prediction),
                "probabilities": {
                    str(label): float(probability)
                    for label, probability in zip(classes, probabilities)
                },
            }
        except Exception as error:
            st.session_state.pop("prediction_result", None)
            st.error(f"Không thể dự đoán: {error}")

    prediction_result = st.session_state.get("prediction_result")
    if prediction_result:
        st.subheader("3. Kết quả dự đoán")
        prediction = prediction_result["prediction"]
        if prediction == "Dropout":
            st.error(f"Kết quả: {prediction}")
        elif prediction == "Enrolled":
            st.warning(f"Kết quả: {prediction}")
        else:
            st.success(f"Kết quả: {prediction}")

        probability_df = pd.DataFrame(
            {
                "Lớp": list(prediction_result["probabilities"].keys()),
                "Xác suất": list(prediction_result["probabilities"].values()),
            }
        ).set_index("Lớp")
        st.write("Xác suất dự đoán của từng lớp")
        st.bar_chart(probability_df)

else:
    st.info("Hãy chọn học kỳ, thuật toán và nhấn **Train mô hình** trước khi nhập dữ liệu.")

st.divider()
st.caption(
    "Lưu ý: Kết quả chỉ phục vụ mục đích học tập và nghiên cứu, "
    "không dùng làm căn cứ tự động để đưa ra quyết định đối với sinh viên."
)

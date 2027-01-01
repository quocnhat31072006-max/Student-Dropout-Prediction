import sys
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Cho phép import các hàm từ preprocessing.py
sys.path.append(str(Path(__file__).resolve().parent))

from preprocessing import (
    load_data,
    split_features_target,
    create_dt_preprocessor,
    TARGET_COL
)


# ============================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models"

RESULT_DIR = (
    ROOT_DIR
    / "results"
    / "decision_tree"
    / "tuning"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CẤU HÌNH TÌM KIẾM SIÊU THAM SỐ
# ============================================================

PARAM_GRID = {
    "mo_hinh__max_depth": [
        None,
        10,
        20,
        30
    ],

    "mo_hinh__min_samples_split": [
        2,
        10,
        20
    ],

    "mo_hinh__min_samples_leaf": [
        1,
        5,
        10
    ],

    "mo_hinh__ccp_alpha": [
        0.0,
        0.0001,
        0.001,
        0.01
    ]
}


# ============================================================
# 3. TẠO PIPELINE
# ============================================================

def create_pipeline(numerical_cols):

    tien_xu_ly = create_dt_preprocessor(
        numerical_cols
    )

    mo_hinh = DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    )

    pipeline = Pipeline([
        (
            "tien_xu_ly",
            tien_xu_ly
        ),

        (
            "mo_hinh",
            mo_hinh
        )
    ])

    return pipeline


# ============================================================
# 4. ĐÁNH GIÁ MÔ HÌNH
# ============================================================

def evaluate_model(y_true, y_pred):

    return {
        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    }


# ============================================================
# 5. TỐI ƯU DECISION TREE
# ============================================================

def tune_decision_tree(
    X_train,
    X_test,
    y_train,
    y_test,
    numerical_cols,
    semester
):

    print("\n" + "=" * 65)
    print(f"TỐI ƯU DECISION TREE - {semester.upper()}")
    print("=" * 65)

    # --------------------------------------------------------
    # Bước 1: Tạo Pipeline
    # --------------------------------------------------------

    pipeline = create_pipeline(
        numerical_cols
    )

    # --------------------------------------------------------
    # Bước 2: Thiết lập Cross-validation
    # --------------------------------------------------------

    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # --------------------------------------------------------
    # Bước 3: GridSearchCV
    # --------------------------------------------------------

    grid_search = GridSearchCV(
        estimator=pipeline,

        param_grid=PARAM_GRID,

        scoring="f1_macro",

        cv=cross_validation,

        n_jobs=-1,

        refit=True,

        return_train_score=True,

        verbose=1
    )

    print("\nBắt đầu tìm kiếm siêu tham số...")

    grid_search.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Bước 4: Hiển thị cấu hình tốt nhất
    # --------------------------------------------------------

    print("\nĐÃ TÌM ĐƯỢC CẤU HÌNH TỐT NHẤT")
    print("-" * 50)

    print(
        "Macro-F1 tốt nhất trên Cross-validation:",
        round(grid_search.best_score_, 4)
    )

    print("\nCác siêu tham số tốt nhất:")

    for parameter, value in grid_search.best_params_.items():

        print(f"{parameter}: {value}")

    best_model = grid_search.best_estimator_

    # --------------------------------------------------------
    # Bước 5: Dự đoán Train và Test
    # --------------------------------------------------------

    y_train_pred = best_model.predict(
        X_train
    )

    y_test_pred = best_model.predict(
        X_test
    )

    train_metrics = evaluate_model(
        y_train,
        y_train_pred
    )

    test_metrics = evaluate_model(
        y_test,
        y_test_pred
    )

    # --------------------------------------------------------
    # Bước 6: So sánh Train và Test
    # --------------------------------------------------------

    comparison = pd.DataFrame(
        [
            train_metrics,
            test_metrics
        ],
        index=[
            "Train",
            "Test"
        ]
    )

    print("\nSO SÁNH TRAIN VÀ TEST")
    print("-" * 65)

    print(
        comparison.round(4).to_string()
    )

    accuracy_gap = (
        train_metrics["accuracy"]
        - test_metrics["accuracy"]
    )

    f1_gap = (
        train_metrics["f1_macro"]
        - test_metrics["f1_macro"]
    )

    print("\nGENERALIZATION GAP")
    print("-" * 40)

    print(f"Accuracy gap: {accuracy_gap:.4f}")
    print(f"Macro-F1 gap: {f1_gap:.4f}")

    # --------------------------------------------------------
    # Bước 7: Classification Report
    # --------------------------------------------------------

    print("\nCLASSIFICATION REPORT - TEST")
    print("-" * 65)

    print(
        classification_report(
            y_test,
            y_test_pred,
            zero_division=0
        )
    )

    report = classification_report(
        y_test,
        y_test_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(
        report
    ).transpose()

    report_path = (
        RESULT_DIR
        / f"classification_report_{semester}.csv"
    )

    report_df.to_csv(
        report_path,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Bước 8: Confusion Matrix
    # --------------------------------------------------------

    labels = sorted(
        pd.unique(y_test)
    )

    cm = confusion_matrix(
        y_test,
        y_test_pred,
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    print("\nCONFUSION MATRIX - TEST")
    print("-" * 50)

    print(cm_df)

    cm_path = (
        RESULT_DIR
        / f"confusion_matrix_{semester}.csv"
    )

    cm_df.to_csv(
        cm_path,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Bước 9: Lưu toàn bộ kết quả GridSearchCV
    # --------------------------------------------------------

    cv_results = pd.DataFrame(
        grid_search.cv_results_
    )

    cv_results = cv_results.sort_values(
        by="rank_test_score"
    )

    cv_path = (
        RESULT_DIR
        / f"grid_search_results_{semester}.csv"
    )

    cv_results.to_csv(
        cv_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Bước 10: Lưu mô hình tối ưu
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR
        / f"decision_tree_tuned_{semester}.pkl"
    )

    joblib.dump(
        best_model,
        model_path
    )

    print("\nĐÃ LƯU MÔ HÌNH TỐI ƯU:")
    print(model_path)

    # --------------------------------------------------------
    # Bước 11: Trả về kết quả
    # --------------------------------------------------------

    return {
        "semester": semester,

        "cv_best_f1_macro": grid_search.best_score_,

        "train_accuracy": train_metrics["accuracy"],
        "test_accuracy": test_metrics["accuracy"],

        "train_precision_macro": train_metrics["precision_macro"],
        "test_precision_macro": test_metrics["precision_macro"],

        "train_recall_macro": train_metrics["recall_macro"],
        "test_recall_macro": test_metrics["recall_macro"],

        "train_f1_macro": train_metrics["f1_macro"],
        "test_f1_macro": test_metrics["f1_macro"],

        "accuracy_gap": accuracy_gap,
        "f1_gap": f1_gap,

        "best_params": str(grid_search.best_params_),

        "tree_depth": best_model.named_steps[
            "mo_hinh"
        ].get_depth(),

        "n_leaves": best_model.named_steps[
            "mo_hinh"
        ].get_n_leaves()
    }


# ============================================================
# 6. CHƯƠNG TRÌNH CHÍNH
# ============================================================

def main():

    print("=" * 65)
    print("STUDENT DROPOUT PREDICTION")
    print("TỐI ƯU DECISION TREE BẰNG GRIDSEARCHCV")
    print("=" * 65)

    # --------------------------------------------------------
    # Bước 1: Đọc dữ liệu
    # --------------------------------------------------------

    df = load_data()

    print("\nThông tin Dataset:")
    print(f"Số dòng: {df.shape[0]}")
    print(f"Số cột: {df.shape[1]}")

    # --------------------------------------------------------
    # Bước 2: Chia Train và Test
    # Sử dụng đúng cấu hình của Baseline
    # --------------------------------------------------------

    train_indices, test_indices = train_test_split(
        df.index,

        test_size=0.2,

        random_state=42,

        stratify=df[TARGET_COL]
    )

    results = []

    # --------------------------------------------------------
    # Bước 3: Thực hiện cho HK1 và HK2
    # --------------------------------------------------------

    for semester in ["hk1", "hk2"]:

        print("\n" + "=" * 65)
        print(f"CHUẨN BỊ DỮ LIỆU - {semester.upper()}")
        print("=" * 65)

        X, y, numerical_cols = split_features_target(
            df,
            semester
        )

        X_train = X.loc[train_indices]
        X_test = X.loc[test_indices]

        y_train = y.loc[train_indices]
        y_test = y.loc[test_indices]

        print("\nKích thước dữ liệu:")
        print("Train:", X_train.shape)
        print("Test :", X_test.shape)

        # ----------------------------------------------------
        # Bước 4: Tối ưu mô hình
        # ----------------------------------------------------

        result = tune_decision_tree(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            numerical_cols=numerical_cols,
            semester=semester
        )

        results.append(result)

    # --------------------------------------------------------
    # Bước 5: Lưu bảng tổng hợp
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    summary_path = (
        RESULT_DIR
        / "tuning_summary.csv"
    )

    results_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 65)
    print("TỔNG HỢP KẾT QUẢ DECISION TREE SAU TỐI ƯU")
    print("=" * 65)

    print(
        results_df.to_string(
            index=False
        )
    )

    print("\nĐã lưu bảng tổng hợp:")
    print(summary_path)

    print("\nHOÀN TẤT QUÁ TRÌNH TỐI ƯU DECISION TREE!")


# ============================================================
# 7. CHẠY CHƯƠNG TRÌNH
# ============================================================

if __name__ == "__main__":

    main()
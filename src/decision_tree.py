
import sys
from pathlib import Path

import joblib
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

sys.path.append(str(Path(__file__).resolve().parent))

from preprocessing import prepare_data


ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models"
RESULT_DIR = ROOT_DIR / "results" / "decision_tree"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )
    }


def train_decision_tree(data, semester):

    print("\n" + "=" * 60)
    print(f"DECISION TREE - {semester.upper()}")
    print("=" * 60)

    X_train = data["X_train_dt"]
    X_test = data["X_test_dt"]

    y_train = data["y_train"]
    y_test = data["y_test"]

    # 1. Khởi tạo mô hình baseline
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )

    # 2. Huấn luyện
    model.fit(X_train, y_train)

    print("\nHuấn luyện hoàn tất!")

    # 3. Dự đoán trên cả Train và Test
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # 4. Đánh giá
    train_metrics = calculate_metrics(y_train, y_train_pred)
    test_metrics = calculate_metrics(y_test, y_test_pred)

    print("\nSO SÁNH TRAIN VÀ TEST")
    print("-" * 60)

    comparison = pd.DataFrame(
        [train_metrics, test_metrics],
        index=["Train", "Test"]
    )

    print(comparison.to_string(float_format=lambda x: f"{x:.4f}"))

    # 5. Tính khoảng cách giữa Train và Test
    accuracy_gap = (
        train_metrics["accuracy"] - test_metrics["accuracy"]
    )

    f1_gap = (
        train_metrics["f1_macro"] - test_metrics["f1_macro"]
    )

    print("\nGENERALIZATION GAP")
    print("-" * 40)
    print(f"Accuracy gap : {accuracy_gap:.4f}")
    print(f"Macro-F1 gap : {f1_gap:.4f}")

    # 6. Classification Report trên Test
    print("\nCLASSIFICATION REPORT - TEST")
    print("-" * 60)

    print(classification_report(
        y_test,
        y_test_pred,
        zero_division=0
    ))

    report = classification_report(
        y_test,
        y_test_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = (
        RESULT_DIR / f"classification_report_{semester}.csv"
    )

    report_df.to_csv(
        report_path,
        encoding="utf-8-sig"
    )

    # 7. Confusion Matrix trên Test
    labels = sorted(pd.unique(y_test))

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

    cm_path = RESULT_DIR / f"confusion_matrix_{semester}.csv"

    cm_df.to_csv(
        cm_path,
        encoding="utf-8-sig"
    )

    print("\nCONFUSION MATRIX - TEST")
    print(cm_df)

    # 8. Lưu mô hình
    model_path = MODEL_DIR / f"decision_tree_{semester}.pkl"

    joblib.dump(
        {
            "model": model,
            "preprocessor": data["dt_preprocessor"]
        },
        model_path
    )

    print(f"\nĐã lưu mô hình: {model_path}")

    # 9. Trả về kết quả
    return {
        "semester": semester,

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

        "tree_depth": model.get_depth(),
        "n_leaves": model.get_n_leaves()
    }


def main():

    print("=" * 60)
    print("STUDENT DROPOUT PREDICTION")
    print("DECISION TREE - OVERFITTING CHECK")
    print("=" * 60)

    datasets = prepare_data()

    results = []

    # Huấn luyện HK1
    results.append(
        train_decision_tree(datasets["hk1"], "hk1")
    )

    # Huấn luyện HK2
    results.append(
        train_decision_tree(datasets["hk2"], "hk2")
    )

    # Lưu kết quả tổng hợp
    results_df = pd.DataFrame(results)

    results_path = RESULT_DIR / "overfitting_check.csv"

    results_df.to_csv(
        results_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("TỔNG HỢP KIỂM TRA OVERFITTING")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print(f"\nĐã lưu kết quả tại: {results_path}")


if __name__ == "__main__":
    main()

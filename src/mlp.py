
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Cho phép import preprocessing.py
sys.path.append(str(Path(__file__).resolve().parent))

from preprocessing import prepare_data


# ============================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models"

RESULT_DIR = ROOT_DIR / "results" / "mlp"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CẤU HÌNH MLP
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
    "random_state": 42
}


# ============================================================
# 3. TẠO MÔ HÌNH MLP
# ============================================================

def create_mlp_model():

    model = MLPClassifier(
        **MLP_CONFIG
    )

    return model


# ============================================================
# 4. HÀM ĐÁNH GIÁ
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
# 5. VẼ LOSS CURVE
# ============================================================

def save_loss_curve(model, semester):

    plt.figure(figsize=(9, 5))

    plt.plot(
        model.loss_curve_,
        label="Training Loss"
    )

    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title(
        f"MLP Training Loss - {semester.upper()}"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = (
        RESULT_DIR /
        f"loss_curve_{semester}.png"
    )

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()

    print("Đã lưu Loss Curve:", output_path)


# ============================================================
# 6. HUẤN LUYỆN MLP
# ============================================================

def train_mlp(data, semester):

    print("\n" + "=" * 65)
    print(f"HUẤN LUYỆN MLP - {semester.upper()}")
    print("=" * 65)

    # --------------------------------------------------------
    # Lấy dữ liệu đã tiền xử lý
    # --------------------------------------------------------

    X_train = data["X_train_mlp"]
    X_test = data["X_test_mlp"]

    y_train = data["y_train"]
    y_test = data["y_test"]

    print("\nKích thước dữ liệu:")
    print("Train:", X_train.shape)
    print("Test :", X_test.shape)

    # --------------------------------------------------------
    # Khởi tạo mô hình
    # --------------------------------------------------------

    model = create_mlp_model()

    print("\nCấu hình MLP:")
    print(MLP_CONFIG)

    # --------------------------------------------------------
    # Huấn luyện
    # --------------------------------------------------------

    print("\nBắt đầu huấn luyện...")

    model.fit(
        X_train,
        y_train
    )

    print("\nHuấn luyện hoàn tất!")

    print("Số vòng lặp thực tế:", model.n_iter_)

    print("Số lớp đầu ra:", model.n_outputs_)

    print("Các lớp:", model.classes_)

    # --------------------------------------------------------
    # Dự đoán Train và Test
    # --------------------------------------------------------

    y_train_pred = model.predict(
        X_train
    )

    y_test_pred = model.predict(
        X_test
    )

    # --------------------------------------------------------
    # Đánh giá Train
    # --------------------------------------------------------

    train_metrics = evaluate_model(
        y_train,
        y_train_pred
    )

    # --------------------------------------------------------
    # Đánh giá Test
    # --------------------------------------------------------

    test_metrics = evaluate_model(
        y_test,
        y_test_pred
    )

    print("\n" + "-" * 65)
    print("SO SÁNH TRAIN VÀ TEST")
    print("-" * 65)

    comparison_df = pd.DataFrame(
        [
            train_metrics,
            test_metrics
        ],
        index=["Train", "Test"]
    )

    print(
        comparison_df.round(4).to_string()
    )

    # --------------------------------------------------------
    # Generalization Gap
    # --------------------------------------------------------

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

    print(f"Accuracy Gap: {accuracy_gap:.4f}")
    print(f"Macro-F1 Gap : {f1_gap:.4f}")

    # --------------------------------------------------------
    # Classification Report
    # --------------------------------------------------------

    print("\nCLASSIFICATION REPORT - TEST")
    print("-" * 65)

    report_text = classification_report(
        y_test,
        y_test_pred,
        zero_division=0
    )

    print(report_text)

    report_dict = classification_report(
        y_test,
        y_test_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(
        report_dict
    ).transpose()

    report_path = (
        RESULT_DIR /
        f"classification_report_{semester}.csv"
    )

    report_df.to_csv(
        report_path,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_test_pred,
        labels=model.classes_
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            f"Thực tế: {label}"
            for label in model.classes_
        ],
        columns=[
            f"Dự đoán: {label}"
            for label in model.classes_
        ]
    )

    cm_path = (
        RESULT_DIR /
        f"confusion_matrix_{semester}.csv"
    )

    cm_df.to_csv(
        cm_path,
        encoding="utf-8-sig"
    )

    print("\nCONFUSION MATRIX")
    print(cm_df)

    # --------------------------------------------------------
    # Lưu Loss Curve
    # --------------------------------------------------------

    save_loss_curve(
        model,
        semester
    )

    # --------------------------------------------------------
    # Lưu mô hình và preprocessor
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR /
        f"mlp_{semester}.pkl"
    )

    artifact = {
        "model": model,
        "preprocessor": data["mlp_preprocessor"],
        "classes": model.classes_,
        "semester": semester,
        "config": MLP_CONFIG
    }

    joblib.dump(
        artifact,
        model_path
    )

    print("\nĐã lưu mô hình:", model_path)

    # --------------------------------------------------------
    # Tổng hợp kết quả
    # --------------------------------------------------------

    result = {
        "semester": semester.upper(),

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

        "iterations": model.n_iter_,

        "hidden_layer_sizes": str(
            model.hidden_layer_sizes
        )
    }

    return result


# ============================================================
# 7. CHƯƠNG TRÌNH CHÍNH
# ============================================================

def main():

    print("=" * 65)
    print("STUDENT DROPOUT PREDICTION")
    print("HUẤN LUYỆN MULTILAYER PERCEPTRON")
    print("=" * 65)

    # --------------------------------------------------------
    # Chuẩn bị dữ liệu
    # --------------------------------------------------------

    print("\nĐang chuẩn bị dữ liệu...")

    data = prepare_data()

    results = []

    # --------------------------------------------------------
    # Huấn luyện HK1 và HK2
    # --------------------------------------------------------

    for semester in ["hk1", "hk2"]:

        current_data = data[semester]

        result = train_mlp(
            data=current_data,
            semester=semester
        )

        results.append(result)

    # --------------------------------------------------------
    # Lưu bảng tổng hợp
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    summary_path = (
        RESULT_DIR /
        "mlp_summary.csv"
    )

    results_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 65)
    print("TỔNG HỢP KẾT QUẢ MLP")
    print("=" * 65)

    print(
        results_df.round(4).to_string(
            index=False
        )
    )

    print("\nĐã lưu bảng tổng hợp:")
    print(summary_path)

    print("\nHOÀN TẤT HUẤN LUYỆN MLP!")


# ============================================================
# 8. CHẠY CHƯƠNG TRÌNH
# ============================================================

if __name__ == "__main__":

    main()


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


# ==========================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models"
RESULT_DIR = ROOT_DIR / "results" / "decision_tree"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. HUẤN LUYỆN DECISION TREE
# ==========================================

def train_decision_tree(data, semester):

    print("\n" + "=" * 60)
    print(f"HUẤN LUYỆN DECISION TREE - {semester.upper()}")
    print("=" * 60)

    X_train = data["X_train_dt"]
    X_test = data["X_test_dt"]

    y_train = data["y_train"]
    y_test = data["y_test"]

    # Khởi tạo mô hình
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )

    # Huấn luyện
    model.fit(X_train, y_train)

    print("\nHuấn luyện hoàn tất!")

    # ======================================
    # 3. DỰ ĐOÁN
    # ======================================

    y_pred = model.predict(X_test)

    # ======================================
    # 4. ĐÁNH GIÁ MÔ HÌNH
    # ======================================

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    print("\nKẾT QUẢ ĐÁNH GIÁ")
    print("-" * 40)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"Macro-F1  : {f1:.4f}")

    # ======================================
    # 5. CLASSIFICATION REPORT
    # ======================================

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = (
        RESULT_DIR /
        f"classification_report_{semester}.csv"
    )

    report_df.to_csv(
        report_path,
        encoding="utf-8-sig"
    )

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    # ======================================
    # 6. CONFUSION MATRIX
    # ======================================

    labels = sorted(pd.unique(y_test))

    cm = confusion_matrix(
        y_test,
        y_pred,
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

    print("\nCONFUSION MATRIX")
    print(cm_df)

    # ======================================
    # 7. LƯU MÔ HÌNH
    # ======================================

    model_path = MODEL_DIR / f"decision_tree_{semester}.pkl"

    joblib.dump(
        {
            "model": model,
            "preprocessor": data["dt_preprocessor"]
        },
        model_path
    )

    print(f"\nĐã lưu mô hình: {model_path}")

    # ======================================
    # 8. TRẢ VỀ KẾT QUẢ
    # ======================================

    return {
        "semester": semester,
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "tree_depth": model.get_depth(),
        "n_leaves": model.get_n_leaves()
    }


# ==========================================
# 9. CHƯƠNG TRÌNH CHÍNH
# ==========================================

def main():

    print("=" * 60)
    print("STUDENT DROPOUT PREDICTION")
    print("DECISION TREE TRAINING")
    print("=" * 60)

    # Chuẩn bị dữ liệu
    datasets = prepare_data()

    results = []

    # Huấn luyện HK1
    result_hk1 = train_decision_tree(
        datasets["hk1"],
        "hk1"
    )

    results.append(result_hk1)

    # Huấn luyện HK2
    result_hk2 = train_decision_tree(
        datasets["hk2"],
        "hk2"
    )

    results.append(result_hk2)

    # Lưu bảng tổng hợp
    results_df = pd.DataFrame(results)

    results_path = RESULT_DIR / "metrics.csv"

    results_df.to_csv(
        results_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("TỔNG HỢP KẾT QUẢ DECISION TREE")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print(f"\nĐã lưu kết quả tại: {results_path}")


if __name__ == "__main__":
    main()

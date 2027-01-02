
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import CATEGORICAL_COLS


# ============================================================
# 1. KHAI BÁO ĐƯỜNG DẪN
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT_DIR / "models"

RESULT_DIR = (
    ROOT_DIR
    / "results"
    / "decision_tree"
    / "analysis"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. PHÂN TÍCH FEATURE IMPORTANCE CHI TIẾT
# ============================================================

def analyze_feature_importance(semester):

    print("\n" + "=" * 65)
    print(f"PHÂN TÍCH FEATURE IMPORTANCE - {semester.upper()}")
    print("=" * 65)

    model_path = (
        MODEL_DIR
        / f"decision_tree_tuned_{semester}.pkl"
    )

    model = joblib.load(model_path)

    preprocessor = model.named_steps["tien_xu_ly"]

    decision_tree = model.named_steps["mo_hinh"]

    feature_names = preprocessor.get_feature_names_out()

    importances = decision_tree.feature_importances_

    if len(feature_names) != len(importances):
        raise ValueError(
            "Số lượng tên đặc trưng không khớp "
            "với số lượng Feature Importance."
        )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    })

    importance_df = (
        importance_df
        .sort_values(
            by="importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # Lưu kết quả chi tiết
    csv_path = (
        RESULT_DIR
        / f"feature_importance_{semester}.csv"
    )

    importance_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    # In Top 15
    print("\nTOP 15 ĐẶC TRƯNG QUAN TRỌNG NHẤT")
    print("-" * 65)

    print(
        importance_df.head(15).to_string(index=False)
    )

    # Vẽ biểu đồ Top 15
    top_features = importance_df.head(15)

    plt.figure(figsize=(12, 7))

    plt.barh(
        top_features["feature"].iloc[::-1],
        top_features["importance"].iloc[::-1]
    )

    plt.xlabel("Feature Importance")
    plt.ylabel("Đặc trưng")
    plt.title(
        f"Top 15 Feature Importance - {semester.upper()}"
    )

    plt.tight_layout()

    chart_path = (
        RESULT_DIR
        / f"feature_importance_{semester}.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nĐã lưu bảng: {csv_path}")
    print(f"Đã lưu biểu đồ: {chart_path}")

    return importance_df


# ============================================================
# 3. TỔNG HỢP FEATURE IMPORTANCE THEO ĐẶC TRƯNG GỐC
# ============================================================

def aggregate_feature_importance(importance_df):

    aggregated = {}

    for _, row in importance_df.iterrows():

        feature_name = row["feature"]
        importance = row["importance"]

        original_feature = None

        # ----------------------------------------------------
        # Nhóm các đặc trưng One-Hot Encoding
        # ----------------------------------------------------

        if feature_name.startswith("categorical__"):

            encoded_name = feature_name.replace(
                "categorical__",
                "",
                1
            )

            # Tìm tên biến gốc tương ứng
            for column in CATEGORICAL_COLS:

                if encoded_name.startswith(column + "_"):

                    original_feature = column
                    break

            if original_feature is None:

                raise ValueError(
                    f"Không xác định được biến gốc "
                    f"của đặc trưng: {feature_name}"
                )

        # ----------------------------------------------------
        # Nhóm đặc trưng số
        # ----------------------------------------------------

        elif feature_name.startswith("numerical__"):

            original_feature = feature_name.replace(
                "numerical__",
                "",
                1
            )

        # ----------------------------------------------------
        # Nhóm đặc trưng nhị phân
        # ----------------------------------------------------

        elif feature_name.startswith("binary__"):

            original_feature = feature_name.replace(
                "binary__",
                "",
                1
            )

        else:

            raise ValueError(
                f"Không xác định được nhóm đặc trưng: "
                f"{feature_name}"
            )

        # Cộng importance của các cột cùng biến gốc
        aggregated[original_feature] = (
            aggregated.get(original_feature, 0)
            + importance
        )

    # Chuyển thành DataFrame
    result_df = pd.DataFrame(
        list(aggregated.items()),
        columns=[
            "feature",
            "importance"
        ]
    )

    result_df = (
        result_df
        .sort_values(
            by="importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return result_df


# ============================================================
# 4. LƯU VÀ VẼ BIỂU ĐỒ FEATURE IMPORTANCE ĐÃ TỔNG HỢP
# ============================================================

def save_aggregated_results(semester, aggregated_df):

    print("\n" + "=" * 65)
    print(
        f"FEATURE IMPORTANCE THEO ĐẶC TRƯNG GỐC - "
        f"{semester.upper()}"
    )
    print("=" * 65)

    print("\nBẢNG XẾP HẠNG ĐẶC TRƯNG GỐC")
    print("-" * 65)

    print(aggregated_df.to_string(index=False))

    # Lưu CSV
    csv_path = (
        RESULT_DIR
        / f"feature_importance_grouped_{semester}.csv"
    )

    aggregated_df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Vẽ biểu đồ Top 15
    top_features = aggregated_df.head(15)

    plt.figure(figsize=(12, 7))

    plt.barh(
        top_features["feature"].iloc[::-1],
        top_features["importance"].iloc[::-1]
    )

    plt.xlabel("Feature Importance")
    plt.ylabel("Đặc trưng gốc")

    plt.title(
        f"Grouped Feature Importance - {semester.upper()}"
    )

    plt.tight_layout()

    chart_path = (
        RESULT_DIR
        / f"feature_importance_grouped_{semester}.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\nĐã lưu bảng tổng hợp: {csv_path}")
    print(f"Đã lưu biểu đồ tổng hợp: {chart_path}")


# ============================================================
# 5. CHƯƠNG TRÌNH CHÍNH
# ============================================================

def main():

    print("=" * 65)
    print("STUDENT DROPOUT PREDICTION")
    print("PHÂN TÍCH FEATURE IMPORTANCE - DECISION TREE")
    print("=" * 65)

    for semester in ["hk1", "hk2"]:

        # Phân tích chi tiết
        importance_df = analyze_feature_importance(
            semester
        )

        # Tổng hợp theo đặc trưng gốc
        aggregated_df = aggregate_feature_importance(
            importance_df
        )

        # Lưu bảng và biểu đồ
        save_aggregated_results(
            semester,
            aggregated_df
        )

    print("\n" + "=" * 65)
    print("HOÀN THÀNH PHÂN TÍCH FEATURE IMPORTANCE")
    print("=" * 65)


if __name__ == "__main__":
    main()

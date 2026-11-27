import os
import pandas as pd

from src.preprocessing import preprocess_pipeline
from src.feature_selection import select_top_features, filter_features
from src.models import compare_feature_sets
from src.visualization import (
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_curves,
    plot_confusion_matrix,
)
from src.explainability import run_shap_analysis


# Proje genel ayarlari
DATA_PATH = "data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
OUTPUT_DIR = "results"
TOP_K_FEATURES = 15
RANDOM_STATE = 42
BEST_MODEL_NAME = "XGBoost"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Veri yukleme, temizleme, katmanli bolme ve olcekleme
    print("=== 1. VERI ON ISLEME ===")
    X_train, X_test, y_train, y_test, _ = preprocess_pipeline(
        DATA_PATH, test_size=0.2, random_state=RANDOM_STATE
    )

    # 2. Yalnizca egitim seti uzerinde ozellik secimi (78 -> 15)
    print("\n=== 2. OZELLIK SECIMI (78 -> 15) ===")
    selected_features, importance_df = select_top_features(
        X_train, y_train, top_k=TOP_K_FEATURES, random_state=RANDOM_STATE
    )
    X_train_sel, X_test_sel = filter_features(X_train, X_test, selected_features)
    importance_df.to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False)

    # 3. 5 modelin 78 ve 15 ozellikte egitimi, dogruluk ve hiz (ms) karsilastirmasi
    print("\n=== 3. MODEL EGITIMI VE KARSILASTIRMA ===")
    all_results, _, _, models_sel, preds_sel = compare_feature_sets(
        X_train, X_test, X_train_sel, X_test_sel,
        y_train, y_test, random_state=RANDOM_STATE
    )
    all_results.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    print("\n--- Model Karsilastirma Tablosu ---")
    print(all_results.to_string(index=False))

    # 4. Rapor grafiklerinin uretilmesi
    print("\n=== 4. GRAFIKLER OLUSTURULUYOR ===")
    plot_feature_importance(importance_df, output_dir=OUTPUT_DIR, top_k=TOP_K_FEATURES)
    plot_model_comparison(all_results, output_dir=OUTPUT_DIR)
    plot_roc_curves(preds_sel, y_test, output_dir=OUTPUT_DIR, label_suffix=f"{TOP_K_FEATURES} Ozellik")
    plot_confusion_matrix(preds_sel[BEST_MODEL_NAME]["cm"], model_name=BEST_MODEL_NAME, output_dir=OUTPUT_DIR)

    # 5. En iyi model (15 ozellikli XGBoost) icin SHAP aciklanabilirlik analizi
    print(f"\n=== 5. SHAP ANALIZI ({BEST_MODEL_NAME} - {TOP_K_FEATURES} Ozellik) ===")
    shap_df = run_shap_analysis(
        models_sel[BEST_MODEL_NAME],
        X_test_sel,
        output_dir=OUTPUT_DIR,
        sample_size=2000,
        random_state=RANDOM_STATE,
    )
    shap_df.to_csv(os.path.join(OUTPUT_DIR, "shap_importance.csv"), index=False)

    print(f"\nTum islem tamamlandi! Sonuclar '{OUTPUT_DIR}/' klasorune kaydedildi.")


if __name__ == "__main__":
    main()

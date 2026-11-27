import os
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def run_shap_analysis(model, X_test, output_dir="results", sample_size=2000, random_state=42):
    """En iyi agac tabanli model (XGBoost) icin SHAP aciklanabilirlik analizi yapar ve grafikleri kaydeder."""
    os.makedirs(output_dir, exist_ok=True)

    # 44 bin satirin tamami yerine temsili bir orneklemle hem hizli hem net sonuc aliyoruz
    if len(X_test) > sample_size:
        X_sample = X_test.sample(n=sample_size, random_state=random_state)
    else:
        X_sample = X_test.copy()

    # TreeExplainer, XGBoost/LightGBM/RandomForest gibi agac modelleri icin ozel ve kesin hesaplama yapar
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Bazi modellerde shap_values iki sinifli liste/3B dizi donebilir; DDoS (1) sinifini aliyoruz
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    # 1. Grafik: SHAP Beeswarm (Ozet) Grafigi - Hangi ozellik DDoS'a mi Normal'e mi itiyor?
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("SHAP Ozet Grafigi (Beeswarm) - XGBoost (15 Ozellik)", fontsize=12, pad=12)
    plt.tight_layout()
    beeswarm_path = os.path.join(output_dir, "shap_summary_beeswarm.png")
    plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {beeswarm_path}")

    # 2. Grafik: SHAP Ortalama Mutlak Etki (Bar) Grafigi
    plt.figure(figsize=(9.5, 6))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.title("SHAP Ortalama Mutlak Etki Siralamasi - XGBoost (15 Ozellik)", fontsize=12, pad=12)
    plt.xlabel("Ortalama |SHAP Degeri| (Modele Etki Buyuklugu)", fontsize=11)
    plt.tight_layout()
    bar_path = os.path.join(output_dir, "shap_importance_bar.png")
    plt.savefig(bar_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Grafik kaydedildi: {bar_path}")

    # Rapor tablosu icin ortalama mutlak SHAP degerlerini sirali tablo olarak hazirliyoruz
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({
        "Feature": X_sample.columns,
        "Mean_Abs_SHAP": mean_abs_shap,
    }).sort_values(by="Mean_Abs_SHAP", ascending=False).reset_index(drop=True)

    print("\nSHAP Ortalama Mutlak Etki Siralamasi (Ilk 10):")
    for i, row in shap_df.head(10).iterrows():
        print(f"  {i + 1:2d}. {row['Feature']:<30s} (mean |SHAP|: {row['Mean_Abs_SHAP']:.4f})")

    return shap_df


if __name__ == "__main__":
    try:
        from src.preprocessing import preprocess_pipeline
        from src.feature_selection import select_top_features, filter_features
        from src.models import train_and_evaluate
    except ImportError:
        from preprocessing import preprocess_pipeline
        from feature_selection import select_top_features, filter_features
        from models import train_and_evaluate

    data_path = "data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    X_train, X_test, y_train, y_test, _ = preprocess_pipeline(data_path)
    selected_features, _ = select_top_features(X_train, y_train, top_k=15)
    X_train_15, X_test_15 = filter_features(X_train, X_test, selected_features)

    _, models_15, _ = train_and_evaluate(X_train_15, X_test_15, y_train, y_test, "15 Ozellik")
    best_model = models_15["XGBoost"]

    run_shap_analysis(best_model, X_test_15, output_dir="results", sample_size=2000)

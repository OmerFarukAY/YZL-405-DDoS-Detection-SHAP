import os
import matplotlib
matplotlib.use("Agg")  # Ekranda pencere acmadan dogrudan PNG olarak kaydetmek icin

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc


# Tum grafiklerde tutarli ve temiz bir gorunum icin genel stil ayari
sns.set_theme(style="whitegrid", font_scale=1.05)


def plot_feature_importance(importance_df, output_dir="results", top_k=15):
    """Secilen en onemli top_k ozelligin yatay cubuk grafigini cizer."""
    os.makedirs(output_dir, exist_ok=True)
    top_df = importance_df.head(top_k).iloc[::-1]  # En onemli ozellik en ustte dursun diye ters ceviriyoruz

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(top_df["Feature"], top_df["Importance"], color="#2b5c8f")

    # Her cubugun ucuna sayisal onem degerini yaziyoruz
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.0015, bar.get_y() + bar.get_height() / 2,
                f"{width:.4f}", va="center", fontsize=9)

    ax.set_xlabel("Random Forest Onem Skoru")
    ax.set_title(f"En Onemli {top_k} Ag Trafigi Ozelligi (78 -> {top_k})")
    ax.set_xlim(0, top_df["Importance"].max() * 1.15)
    plt.tight_layout()

    save_path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Grafik kaydedildi: {save_path}")


def plot_model_comparison(results_df, output_dir="results"):
    """5 modelin 78 vs 15 ozellikte F1 skoru ve tahmin suresini (ms) yan yana karsilastirir."""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # Sol grafik: F1-Skoru karsilastirmasi
    sns.barplot(
        data=results_df,
        x="Model",
        y="F1_Score",
        hue="Feature_Set",
        palette=["#2b5c8f", "#e07a5f"],
        ax=axes[0],
    )
    axes[0].set_title("F1-Skoru Karsilastirmasi (78 vs 15 Ozellik)")
    axes[0].set_ylabel("F1-Skoru")
    axes[0].set_xlabel("")
    axes[0].set_ylim(0.95, 1.008)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(title="Ozellik Seti", loc="lower right")

    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.4f", fontsize=8, padding=3, rotation=90)

    # Sag grafik: Test seti tahmin suresi (ms) karsilastirmasi
    sns.barplot(
        data=results_df,
        x="Model",
        y="Predict_Time_ms",
        hue="Feature_Set",
        palette=["#2b5c8f", "#e07a5f"],
        ax=axes[1],
    )
    axes[1].set_title("Tahmin Suresi Karsilastirmasi (ms - Dusuk Daha Iyi)")
    axes[1].set_ylabel("Toplam Test Tahmin Suresi (ms)")
    axes[1].set_xlabel("")
    axes[1].set_ylim(0, results_df["Predict_Time_ms"].max() * 1.18)
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(title="Ozellik Seti", loc="upper right")

    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f", fontsize=8.5, padding=3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "model_comparison.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Grafik kaydedildi: {save_path}")


def plot_roc_curves(predictions, y_test, output_dir="results", label_suffix="15 Ozellik"):
    """5 modelin ROC egrilerini sol tarafta tam gorunum, sag tarafta yakinlastirilmis olarak cizer."""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    line_styles = ["-", "--", "-.", ":", "-"]

    for (name, data), ls in zip(predictions.items(), line_styles):
        fpr, tpr, _ = roc_curve(y_test, data["y_prob"])
        roc_auc = auc(fpr, tpr)
        label = f"{name} (AUC = {roc_auc:.4f})"

        axes[0].plot(fpr, tpr, lw=2, linestyle=ls, label=label)
        axes[1].plot(fpr, tpr, lw=2.2, linestyle=ls)

    # Sol grafik: Tam ROC egrisi (0.0 - 1.0)
    axes[0].plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--", label="Rastgele (AUC = 0.50)")
    axes[0].set_xlabel("Yanlis Pozitif Orani (FPR)")
    axes[0].set_ylabel("Dogru Pozitif Orani (TPR)")
    axes[0].set_title(f"ROC Egrileri - Genel Gorunum ({label_suffix})")

    # Sag grafik: Sol ust koseye zoom (y = 0.998 - 1.0002; rastgele cizgisi bu kadrajin disindadir)
    axes[1].set_xlim(-0.0002, 0.005)
    axes[1].set_ylim(0.998, 1.0002)
    axes[1].set_xlabel("Yanlis Pozitif Orani (FPR)")
    axes[1].set_ylabel("Dogru Pozitif Orani (TPR)")
    axes[1].set_title(f"Sol Ust Kose Yakinlastirma (TPR: 0.998 - 1.000)")

    # Iki panel icin alt kisimda tek bir ortak lejant
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.12, 1, 1])
    save_path = os.path.join(output_dir, "roc_curves.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Grafik kaydedildi: {save_path}")


def plot_confusion_matrix(cm, model_name, output_dir="results"):
    """Secilen en iyi modelin Confusion Matrix grafigini TN/FP/FN/TP etiketleriyle cizer."""
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))

    # Her kutunun icine hem sayiyi hem TN/FP/FN/TP etiketini yazdiriyoruz
    labels = [
        [f"{cm[0, 0]}\n(TN)", f"{cm[0, 1]}\n(FP)"],
        [f"{cm[1, 0]}\n(FN)", f"{cm[1, 1]}\n(TP)"],
    ]

    sns.heatmap(
        cm,
        annot=labels,
        fmt="",
        cmap="Blues",
        annot_kws={"size": 12, "weight": "bold"},
        xticklabels=["BENIGN (0)", "DDoS (1)"],
        yticklabels=["BENIGN (0)", "DDoS (1)"],
        ax=ax,
    )
    ax.set_xlabel("Tahmin Edilen Sinif")
    ax.set_ylabel("Gercek Sinif")
    ax.set_title(f"Karisiklik Matrisi - {model_name} (15 Ozellik)")
    plt.tight_layout()

    save_path = os.path.join(output_dir, "confusion_matrix_best.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Grafik kaydedildi: {save_path}")


if __name__ == "__main__":
    try:
        from src.preprocessing import preprocess_pipeline
        from src.feature_selection import select_top_features, filter_features
        from src.models import compare_feature_sets
    except ImportError:
        from preprocessing import preprocess_pipeline
        from feature_selection import select_top_features, filter_features
        from models import compare_feature_sets

    data_path = "data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    X_train, X_test, y_train, y_test, _ = preprocess_pipeline(data_path)
    selected_features, importance_df = select_top_features(X_train, y_train, top_k=15)
    X_train_15, X_test_15 = filter_features(X_train, X_test, selected_features)

    all_results, _, _, _, preds_15 = compare_feature_sets(
        X_train, X_test, X_train_15, X_test_15, y_train, y_test
    )

    plot_feature_importance(importance_df, output_dir="results", top_k=15)
    plot_model_comparison(all_results, output_dir="results")
    plot_roc_curves(preds_15, y_test, output_dir="results", label_suffix="15 Ozellik")
    plot_confusion_matrix(preds_15["XGBoost"]["cm"], model_name="XGBoost", output_dir="results")

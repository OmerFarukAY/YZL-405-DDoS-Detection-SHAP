import time
import warnings
import pandas as pd

# Apple Silicon + NumPy 2.0 kaynakli zararsiz matmul uyarisini gizliyoruz
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def get_models(random_state=42):
    """Karsilastirilacak 5 makine ogrenmesi modelini olusturur."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
            eval_metric="logloss",
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def train_and_evaluate(X_train, X_test, y_train, y_test, feature_set_name, random_state=42):
    """Verilen ozellik seti icin 5 modeli egitir, metrikleri ve tahmin suresini olcer."""
    models = get_models(random_state=random_state)
    results = []
    trained_models = {}
    predictions = {}

    for name, model in models.items():
        # Egitim suresini olcuyoruz (saniye)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time_s = time.perf_counter() - t0

        # Test seti tahmin suresini olcuyoruz (milisaniye)
        t1 = time.perf_counter()
        y_pred = model.predict(X_test)
        predict_time_ms = (time.perf_counter() - t1) * 1000

        # ROC-AUC ve ROC egrisi icin DDoS (1) olma olasiliklarini aliyoruz
        y_prob = model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Feature_Set": feature_set_name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1_Score": f1_score(y_test, y_pred),
            "ROC_AUC": roc_auc_score(y_test, y_prob),
            "Train_Time_s": train_time_s,
            "Predict_Time_ms": predict_time_ms,
        })

        trained_models[name] = model
        predictions[name] = {
            "y_pred": y_pred,
            "y_prob": y_prob,
            "cm": confusion_matrix(y_test, y_pred),
        }

    results_df = pd.DataFrame(results)
    return results_df, trained_models, predictions


def compare_feature_sets(X_train_full, X_test_full, X_train_sel, X_test_sel, y_train, y_test, random_state=42):
    """5 modeli hem 78 ozellikte hem 15 ozellikte calistirip tek tabloda birlestirir."""
    print("\n[1/2] 78 ozellik ile modeller egitiliyor...")
    res_full, models_full, preds_full = train_and_evaluate(
        X_train_full, X_test_full, y_train, y_test,
        feature_set_name=f"{X_train_full.shape[1]} Ozellik",
        random_state=random_state,
    )

    print("[2/2] 15 ozellik ile modeller egitiliyor...")
    res_sel, models_sel, preds_sel = train_and_evaluate(
        X_train_sel, X_test_sel, y_train, y_test,
        feature_set_name=f"{X_train_sel.shape[1]} Ozellik",
        random_state=random_state,
    )

    all_results = pd.concat([res_full, res_sel], ignore_index=True)
    return all_results, models_full, preds_full, models_sel, preds_sel


if __name__ == "__main__":
    try:
        from src.preprocessing import preprocess_pipeline
        from src.feature_selection import select_top_features, filter_features
    except ImportError:
        from preprocessing import preprocess_pipeline
        from feature_selection import select_top_features, filter_features

    data_path = "data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    X_train, X_test, y_train, y_test, _ = preprocess_pipeline(data_path)

    selected_features, _ = select_top_features(X_train, y_train, top_k=15)
    X_train_15, X_test_15 = filter_features(X_train, X_test, selected_features)

    all_results, _, _, _, _ = compare_feature_sets(
        X_train, X_test, X_train_15, X_test_15, y_train, y_test
    )

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    print("\n--- Model Karsilastirma Tablosu ---")
    print(all_results.to_string(index=False))

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def select_top_features(X_train, y_train, top_k=15, random_state=42):
    """Yalnizca egitim verisini kullanarak en onemli top_k ozelligi secer."""
    # Veri sizintisi olmamasi icin ozellik secimi sadece X_train ve y_train ile yapilir
    # n_jobs=-1 bilgisayarindaki tum islemci cekirdeklerini kullanarak islemi hizlandirir
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    # Her ozelligin modele ne kadar katki sagladigini (onem skorunu) tablo haline getiriyoruz
    importance_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": rf.feature_importances_,
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

    selected_features = importance_df["Feature"].head(top_k).tolist()

    print(f"\nSecilen en onemli {top_k} ozellik:")
    for i, row in importance_df.head(top_k).iterrows():
        print(f"  {i + 1:2d}. {row['Feature']:<30s} (onem: {row['Importance']:.4f})")

    return selected_features, importance_df


def filter_features(X_train, X_test, selected_features):
    """Hem egitim hem test tablolarini yalnizca secilen sutunlara indirger."""
    return X_train[selected_features].copy(), X_test[selected_features].copy()


if __name__ == "__main__":
    try:
        from src.preprocessing import preprocess_pipeline
    except ImportError:
        from preprocessing import preprocess_pipeline

    data_path = "data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    X_train, X_test, y_train, y_test, _ = preprocess_pipeline(data_path)

    selected_features, importance_df = select_top_features(X_train, y_train, top_k=15)
    X_train_15, X_test_15 = filter_features(X_train, X_test, selected_features)

    print(f"\nOzellik secimi sonrasi boyutlar -> X_train: {X_train_15.shape}, X_test: {X_test_15.shape}")

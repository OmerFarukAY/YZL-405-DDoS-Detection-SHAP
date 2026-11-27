import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_clean_data(filepath):
    """Ham CIC-IDS2017 CSV dosyasini okur, temizler ve X, y olarak ayirir."""
    df = pd.read_csv(filepath)
    print(f"Ham veri boyutu: {df.shape[0]} satir, {df.shape[1]} sutun")

    # CIC-IDS2017 sütun isimlerinin başında/sonunda boşluk oluyor, önce onları temizliyoruz
    df.columns = df.columns.str.strip()

    # Akış süresi 0 olan kayıtlarda bölme işleminden kaynaklı inf değerleri oluşuyor
    before_inf = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    print(f"inf/NaN temizligi: {before_inf - len(df)} satir silindi")

    # Birebir aynı satırlar hem train hem test'e düşerse model ezberler, o yüzden siliyoruz
    before_dup = len(df)
    df = df.drop_duplicates()
    print(f"Tekrar eden satir temizligi: {before_dup - len(df)} satir silindi")

    # Hedef sütunu ikili sayısal formata çeviriyoruz (BENIGN: 0, DDoS: 1)
    y = df["Label"].map({"BENIGN": 0, "DDoS": 1})
    if y.isna().any():
        unknown = df.loc[y.isna(), "Label"].unique()
        raise ValueError(f"Beklenmeyen etiketler bulundu: {unknown}")

    X = df.drop(columns=["Label"])

    benign_count = (y == 0).sum()
    ddos_count = (y == 1).sum()
    print(f"Temiz veri boyutu: {X.shape[0]} satir, {X.shape[1]} ozellik")
    print(f"Sinif dagilimi -> BENIGN (0): {benign_count} (%{benign_count / len(y) * 100:.2f}), "
          f"DDoS (1): {ddos_count} (%{ddos_count / len(y) * 100:.2f})")

    return X, y


def split_and_scale_data(X, y, test_size=0.2, random_state=42):
    """Veriyi katmanlı olarak böler ve veri sızıntısı olmadan ölçekler."""
    # stratify=y sayesinde train ve test setlerinde BENIGN/DDoS oranı aynı kalır
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()

    # Data leakage önlemek için ortalama ve standart sapma yalnızca train'den öğrenilir
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X.columns,
        index=X_train.index,
    )
    # Test setine sadece train'de öğrenilen parametrelerle transform uygulanır
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X.columns,
        index=X_test.index,
    )

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def preprocess_pipeline(filepath, test_size=0.2, random_state=42):
    """Veri yukleme, temizleme, bolme ve olcekleme adimlarini sirayla calistirir."""
    X, y = load_and_clean_data(filepath)
    return split_and_scale_data(X, y, test_size=test_size, random_state=random_state)


if __name__ == "__main__":
    data_path = "data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

    X_train, X_test, y_train, y_test, _ = preprocess_pipeline(data_path)

    print("\n--- Kontrol Sonuclari ---")
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Kalan NaN sayisi (train / test): {X_train.isna().sum().sum()} / {X_test.isna().sum().sum()}")
    print(f"DDoS orani -> train: %{y_train.mean() * 100:.2f}, test: %{y_test.mean() * 100:.2f}")

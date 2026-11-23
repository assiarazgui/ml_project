"""Pipeline ML modulaire — Adult Income (Census Income, UCI).

Reprend les étapes du notebook : chargement depuis adult.zip, nettoyage,
ingénierie des variables, encodage, normalisation, classification
(Gradient Boosting ou KNN) et évaluation.
"""

import zipfile

import joblib
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
]
CAT_TO_ENCODE = [
    "workclass", "marital_status", "occupation", "relationship",
    "race", "sex", "age_group",
]
NUMERIC_TO_SCALE = [
    "age", "education_num", "capital_gain", "capital_loss", "hours_per_week",
]


def load_data(zip_path):
    """Charge adult.data et adult.test depuis le zip et les fusionne.

    Args:
        zip_path (str): chemin de adult.zip.

    Returns:
        pd.DataFrame: jeu de données brut (48 842 lignes attendues).
    """
    read_opts = dict(header=None, names=COLUMNS, sep=r",\s*",
                     engine="python", na_values="?")
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("adult.data") as f:
            df_train = pd.read_csv(f, **read_opts)
        with zf.open("adult.test") as f:
            # 1re ligne de adult.test = commentaire à ignorer
            df_test = pd.read_csv(f, skiprows=1, **read_opts)

    # Dans adult.test, les étiquettes se terminent par un point ('>50K.')
    df_test["income"] = df_test["income"].str.replace(".", "", regex=False)
    return pd.concat([df_train, df_test], ignore_index=True)


def clean_data(df):
    """Nettoie et transforme le jeu de données (sans normalisation).

    - imputation par le mode (workclass, occupation, native_country)
    - suppression de fnlwgt et education
    - indicateurs has_capital_gain / has_capital_loss + plafonnement
    - age_group et is_us
    - one-hot encoding + cible binaire income_binary

    Returns:
        pd.DataFrame: données encodées, colonne cible 'income_binary'.
    """
    df = df.copy()

    for col in ["workclass", "occupation", "native_country"]:
        df[col] = df[col].fillna(df[col].mode()[0])

    df = df.drop(columns=["fnlwgt", "education"])

    df["has_capital_gain"] = (df["capital_gain"] > 0).astype(int)
    df["has_capital_loss"] = (df["capital_loss"] > 0).astype(int)
    cap_99 = df.loc[df["capital_gain"] < 99999, "capital_gain"].quantile(0.99)
    df["capital_gain"] = df["capital_gain"].clip(upper=cap_99)

    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 65, 120],
        labels=["<=25", "26-35", "36-45", "46-55", "56-65", "65+"],
    )
    df["is_us"] = (df["native_country"] == "United-States").astype(int)
    df = df.drop(columns=["native_country"])

    df["income_binary"] = (df["income"] == ">50K").astype(int)
    df = pd.get_dummies(df, columns=CAT_TO_ENCODE, drop_first=True)
    df = df.drop(columns=["income"])

    # float pour que la normalisation ne génère pas d'avertissement de type
    return df.astype({c: float for c in NUMERIC_TO_SCALE})


def prepare_data(zip_path, test_size=0.25, random_state=RANDOM_STATE):
    """Charge, nettoie, sépare (train/test) puis normalise les données.

    Le scaler est ajusté sur le train uniquement, puis appliqué au test.

    Returns:
        tuple: X_train, X_test, y_train, y_test, scaler
    """
    df = clean_data(load_data(zip_path))
    X = df.drop(columns=["income_binary"])
    y = df["income_binary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUMERIC_TO_SCALE] = scaler.fit_transform(X_train[NUMERIC_TO_SCALE])
    X_test[NUMERIC_TO_SCALE] = scaler.transform(X_test[NUMERIC_TO_SCALE])
    return X_train, X_test, y_train, y_test, scaler


def train_model(X_train, y_train, model_type="gb", k=5):
    """Entraîne un modèle de classification.

    Args:
        model_type (str): 'gb' (Gradient Boosting) ou 'knn'.
        k (int): nombre de voisins (utilisé seulement pour le KNN).

    Returns:
        modèle scikit-learn entraîné.
    """
    if model_type == "gb":
        model = GradientBoostingClassifier(random_state=RANDOM_STATE)
    elif model_type == "knn":
        model = KNeighborsClassifier(n_neighbors=k)
    else:
        raise ValueError("model_type doit être 'gb' ou 'knn'")
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle : accuracy, précision, rappel, F1, ROC-AUC.

    Returns:
        dict: métriques calculées.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    results = {
        "accuracy": metrics.accuracy_score(y_test, y_pred),
        "precision": metrics.precision_score(y_test, y_pred),
        "recall": metrics.recall_score(y_test, y_pred),
        "f1": metrics.f1_score(y_test, y_pred),
        "roc_auc": metrics.roc_auc_score(y_test, y_proba),
    }
    for name, value in results.items():
        print(f"{name:<10}: {value:.3f}")
    print()
    print(metrics.classification_report(y_test, y_pred,
                                        target_names=["<=50K", ">50K"]))
    print("Matrice de confusion (lignes = réel, colonnes = prédit) :")
    print(metrics.confusion_matrix(y_test, y_pred))
    return results


def save_model(model, path="model.joblib"):
    """Sauvegarde le modèle (ou tout objet) avec joblib."""
    joblib.dump(model, path)
    print(f"Sauvegardé : {path}")


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    return joblib.load(path)

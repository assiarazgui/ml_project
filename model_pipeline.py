"""Pipeline ML modulaire - Adult Income."""

import os
import zipfile

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT = "adult-income"
REGISTERED_MODEL_NAME = "adult-income-model"


COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]
CAT_TO_ENCODE = [
    "workclass",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "age_group",
]
NUMERIC_TO_SCALE = [
    "age",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]


def _check_xy(X, y):
    """Vérifie que X et y sont non vides et de même taille."""
    if len(X) == 0:
        raise ValueError("X est vide")
    if len(X) != len(y):
        raise ValueError(
            f"X ({len(X)} lignes) et y ({len(y)} lignes) n'ont pas la même taille"
        )


def load_data(zip_path):
    """Charge adult.data et adult.test depuis le zip et les fusionne.

    Entrée  : zip_path (str), chemin d'un zip contenant adult.data et adult.test.
    Sortie  : DataFrame de 15 colonnes, income valant '<=50K' ou '>50K'.
    Erreurs : FileNotFoundError si le zip n'existe pas,
              ValueError si un fichier manque ou si les étiquettes sont inattendues.
    """
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Fichier introuvable : {zip_path}")

    read_opts = dict(
        header=None, names=COLUMNS, sep=r",\s*", engine="python", na_values="?"
    )
    with zipfile.ZipFile(zip_path) as zf:
        manquants = {"adult.data", "adult.test"} - set(zf.namelist())
        if manquants:
            raise ValueError(f"Fichiers absents du zip : {sorted(manquants)}")
        with zf.open("adult.data") as f:
            df_train = pd.read_csv(f, **read_opts)
        with zf.open("adult.test") as f:
            df_test = pd.read_csv(f, skiprows=1, **read_opts)

    # adult.test : les étiquettes se terminent par un point ('>50K.')
    df_test["income"] = df_test["income"].str.replace(".", "", regex=False)
    df = pd.concat([df_train, df_test], ignore_index=True)

    # Vérification de la sortie
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{df.shape[1]} colonnes lues au lieu de {len(COLUMNS)}")
    if not set(df["income"].unique()) <= {"<=50K", ">50K"}:
        raise ValueError(f"Étiquettes inattendues : {df['income'].unique()}")
    return df


def clean_data(df):
    """Nettoie, transforme et encode les données (sans normalisation).

    Entrée  : df, DataFrame brut issu de load_data().
    Sortie  : DataFrame numérique avec la colonne cible 'income_binary',
              sans aucune valeur manquante.
    Erreurs : TypeError si df n'est pas un DataFrame,
              ValueError si des colonnes attendues manquent.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df doit être un DataFrame pandas")
    manquantes = set(COLUMNS) - set(df.columns)
    if manquantes:
        raise ValueError(f"Colonnes manquantes : {sorted(manquantes)}")

    df = df.copy()

    # 1. Valeurs manquantes : imputation par le mode
    for col in ["workclass", "occupation", "native_country"]:
        df[col] = df[col].fillna(df[col].mode()[0])

    # 2. Colonnes redondantes / non explicatives
    df = df.drop(columns=["fnlwgt", "education"])

    # 3. Gains / pertes en capital : indicateurs + plafonnement
    df["has_capital_gain"] = (df["capital_gain"] > 0).astype(int)
    df["has_capital_loss"] = (df["capital_loss"] > 0).astype(int)
    cap_99 = df.loc[df["capital_gain"] < 99999, "capital_gain"].quantile(0.99)
    df["capital_gain"] = df["capital_gain"].clip(upper=cap_99)

    # 4. Feature engineering
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 65, 120],
        labels=["<=25", "26-35", "36-45", "46-55", "56-65", "65+"],
    )
    df["is_us"] = (df["native_country"] == "United-States").astype(int)
    df = df.drop(columns=["native_country"])

    # 5. Cible binaire + one-hot encoding
    df["income_binary"] = (df["income"] == ">50K").astype(int)
    df = pd.get_dummies(df, columns=CAT_TO_ENCODE, drop_first=True)
    df = df.drop(columns=["income"])
    df = df.astype({c: float for c in NUMERIC_TO_SCALE})

    # Vérification de la sortie
    if df.isnull().sum().sum() > 0:
        raise ValueError("Des valeurs manquantes subsistent après nettoyage")
    return df


def prepare_data(zip_path, test_size=0.25, random_state=RANDOM_STATE):
    """Charge, nettoie, sépare train/test, puis normalise.

    Entrées : zip_path (str), test_size (float strictement entre 0 et 1).
    Sortie  : X_train, X_test, y_train, y_test, scaler
              (le scaler est ajusté sur le train uniquement).
    Erreurs : ValueError si test_size n'est pas entre 0 et 1.
    """
    if not 0 < test_size < 1:
        raise ValueError(f"test_size doit être entre 0 et 1 (reçu : {test_size})")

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

    # Vérification de la sortie
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("X_train et X_test n'ont pas les mêmes colonnes")
    if len(X_train) + len(X_test) != len(df):
        raise ValueError("Des lignes ont été perdues pendant le découpage")
    return X_train, X_test, y_train, y_test, scaler


def train_model(X_train, y_train, model_type="gb", k=5):
    """Entraîne un modèle de classification.

    Entrées : X_train, y_train (même nombre de lignes, non vides),
              model_type ('gb' ou 'knn'), k (entier >= 1, pour le KNN).
    Sortie  : modèle scikit-learn entraîné.
    Erreurs : ValueError si les données sont vides ou incohérentes,
              si model_type est inconnu ou si k < 1.
    """
    _check_xy(X_train, y_train)
    if model_type == "gb":
        model = GradientBoostingClassifier(random_state=RANDOM_STATE)
    elif model_type == "knn":
        if k < 1:
            raise ValueError("k doit être >= 1")
        model = KNeighborsClassifier(n_neighbors=k)
    else:
        raise ValueError("model_type doit être 'gb' ou 'knn'")
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Calcule et affiche accuracy, précision, rappel, F1 et ROC-AUC.

    Entrées : model (doit avoir predict et predict_proba), X_test, y_test.
    Sortie  : dict {'accuracy', 'precision', 'recall', 'f1', 'roc_auc'},
              chaque valeur étant comprise entre 0 et 1.
    Erreurs : ValueError si les données sont vides ou incohérentes,
              TypeError si le modèle n'a pas predict_proba.
    """
    _check_xy(X_test, y_test)
    if not hasattr(model, "predict_proba"):
        raise TypeError("Le modèle doit avoir une méthode predict_proba")

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    results = {
        "accuracy": metrics.accuracy_score(y_test, y_pred),
        "precision": metrics.precision_score(y_test, y_pred),
        "recall": metrics.recall_score(y_test, y_pred),
        "f1": metrics.f1_score(y_test, y_pred),
        "roc_auc": metrics.roc_auc_score(y_test, y_proba),
    }
    # Vérification de la sortie
    if not all(0 <= v <= 1 for v in results.values()):
        raise ValueError("Métrique hors de [0, 1]")

    for name, value in results.items():
        print(f"{name:<10}: {value:.3f}")
    print()
    print(metrics.classification_report(y_test, y_pred, target_names=["<=50K", ">50K"]))
    print("Matrice de confusion (lignes = réel, colonnes = prédit) :")
    print(metrics.confusion_matrix(y_test, y_pred))
    return results


def save_model(model, path="model.joblib"):
    """Sauvegarde un modèle (ou tout objet) avec joblib.

    Entrées : model (objet à sauvegarder), path (str, extension .joblib).
    Sortie  : aucune (crée le fichier sur le disque).
    Erreurs : ValueError si model est None.
    """
    if model is None:
        raise ValueError("Impossible de sauvegarder un modèle None")
    joblib.dump(model, path)
    print(f"Sauvegardé : {path}")


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé avec joblib.

    Entrée  : path (str), chemin d'un fichier .joblib existant.
    Sortie  : l'objet sauvegardé (modèle ou scaler).
    Erreurs : FileNotFoundError si le fichier n'existe pas.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modèle introuvable : {path} (lancez 'train')")
    return joblib.load(path)


# Plafond de capital_gain utilisé à l'entraînement (quantile 0.99 de clean_data).
CAPITAL_GAIN_CAP = 15024.0
AGE_BINS = [0, 25, 35, 45, 55, 65, 120]
AGE_LABELS = ["<=25", "26-35", "36-45", "46-55", "56-65", "65+"]


def predict(model, scaler, raw):
    """Prédit la classe de revenu pour une observation brute.

    Entrées : model, scaler (ajustés), raw (dict avec age, workclass,
              education_num, marital_status, occupation, relationship, race,
              sex, capital_gain, capital_loss, hours_per_week, native_country).
    Sortie  : dict {'prediction': 0 ou 1, 'label': str, 'probability': float}.
    """
    columns = list(model.feature_names_in_)
    row = dict.fromkeys(columns, 0.0)

    row.update(
        age=float(raw["age"]),
        education_num=float(raw["education_num"]),
        capital_gain=min(float(raw["capital_gain"]), CAPITAL_GAIN_CAP),
        capital_loss=float(raw["capital_loss"]),
        hours_per_week=float(raw["hours_per_week"]),
        has_capital_gain=int(raw["capital_gain"] > 0),
        has_capital_loss=int(raw["capital_loss"] > 0),
        is_us=int(raw["native_country"] == "United-States"),
    )

    age_group = str(pd.cut([raw["age"]], bins=AGE_BINS, labels=AGE_LABELS)[0])
    for prefix, value in [
        ("workclass", raw["workclass"]),
        ("marital_status", raw["marital_status"]),
        ("occupation", raw["occupation"]),
        ("relationship", raw["relationship"]),
        ("race", raw["race"]),
        ("sex", raw["sex"]),
        ("age_group", age_group),
    ]:
        col = f"{prefix}_{value}"
        if col in row:  # sinon : modalité de référence, reste à 0
            row[col] = 1.0

    df = pd.DataFrame([row], columns=columns)
    df[NUMERIC_TO_SCALE] = scaler.transform(df[NUMERIC_TO_SCALE])

    pred = int(model.predict(df)[0])
    proba = float(model.predict_proba(df)[0, 1])
    return {
        "prediction": pred,
        "label": ">50K" if pred == 1 else "<=50K",
        "probability": round(proba, 4),
    }


def setup_mlflow():
    """Configure MLflow : stockage SQLite et expérience du projet.

    Sortie : aucune (MLflow est configuré pour les appels suivants).
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def log_run(model, results, scaler_path="scaler.joblib"):
    """Enregistre un run MLflow : paramètres, métriques, modèle, scaler.

    Entrées : model (modèle scikit-learn entraîné),
              results (dict de métriques issu de evaluate_model),
              scaler_path (str, fichier du scaler, ignoré s'il n'existe pas).
    Sortie  : run_id (str) du run créé.
    Erreurs : ValueError si model ou results sont vides.
    """
    if model is None or not results:
        raise ValueError("model et results sont requis pour log_run")

    setup_mlflow()
    run_name = type(model).__name__
    if hasattr(model, "n_neighbors"):
        run_name += f"_k{model.n_neighbors}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("model_type", type(model).__name__)
        for name, value in model.get_params().items():
            mlflow.log_param(name, value)
        for name, value in results.items():
            mlflow.log_metric(name, value)
        mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        if os.path.exists(scaler_path):
            mlflow.log_artifact(scaler_path)
        print(f"Run MLflow enregistré : {run.info.run_id}")
        return run.info.run_id

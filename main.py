"""Point d'entrée : exécute les étapes du pipeline via des arguments CLI.

Exemples :
    python main.py prepare
    python main.py train --model gb
    python main.py train --model knn --k 11
    python main.py evaluate
    python main.py all
"""

import argparse
import os

import joblib

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_CACHE = "data_split.joblib"
MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline ML — Adult Income")
    parser.add_argument(
        "step", choices=["prepare", "train", "evaluate", "all"], help="Étape à exécuter"
    )
    parser.add_argument("--zip", default="adult.zip", help="Chemin de adult.zip")
    parser.add_argument(
        "--model",
        default="gb",
        choices=["gb", "knn"],
        help="Modèle : gb (Gradient Boosting) ou knn",
    )
    parser.add_argument(
        "--k", type=int, default=5, help="Nombre de voisins (KNN uniquement)"
    )
    return parser.parse_args()


def require(path, hint):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} introuvable : {hint}")


def main():
    args = parse_args()

    if args.step in ("prepare", "all"):
        X_train, X_test, y_train, y_test, scaler = prepare_data(args.zip)
        joblib.dump((X_train, X_test, y_train, y_test), DATA_CACHE)
        save_model(scaler, SCALER_PATH)
        print(
            f"Données préparées -> {DATA_CACHE} "
            f"(train={X_train.shape}, test={X_test.shape})"
        )

    if args.step in ("train", "all"):
        require(DATA_CACHE, "lancez d'abord l'étape 'prepare'.")
        X_train, X_test, y_train, y_test = joblib.load(DATA_CACHE)
        model = train_model(X_train, y_train, model_type=args.model, k=args.k)
        save_model(model, MODEL_PATH)

    if args.step in ("evaluate", "all"):
        require(DATA_CACHE, "lancez d'abord l'étape 'prepare'.")
        require(MODEL_PATH, "lancez d'abord l'étape 'train'.")
        X_train, X_test, y_train, y_test = joblib.load(DATA_CACHE)
        model = load_model(MODEL_PATH)
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()

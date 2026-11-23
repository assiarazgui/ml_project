import subprocess  # nosec
import sys

import joblib
from prefect import flow, task, get_run_logger

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

ZIP_PATH = "adult.zip"
MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_cmd(cmd):
    """Exécute une commande, fait échouer la task en cas d'erreur."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)  # nosec
    logger.info(result.stdout)
    if result.returncode != 0:
        logger.error(result.stderr)
        raise RuntimeError("Échec : " + " ".join(cmd))


@task(name="install-dependencies")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="format-code")
def format_code():
    run_cmd([sys.executable, "-m", "black", *FILES])


@task(name="code-quality")
def code_quality():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=100", *FILES])


@task(name="code-security")
def code_security():
    run_cmd([sys.executable, "-m", "bandit", "-q", *FILES])


@task(name="unit-tests")
def unit_tests():
    run_cmd([sys.executable, "-m", "pytest", "tests", "-v"])


@task(name="prepare-data")
def prepare_data_task(zip_path=ZIP_PATH):
    return prepare_data(zip_path)


@task(name="train-model")
def train_model_task(data, model_type="gb", k=5):
    X_train, X_test, y_train, y_test, scaler = data
    model = train_model(X_train, y_train, model_type=model_type, k=k)
    return model


@task(name="save-model")
def save_model_task(model, data, path=MODEL_PATH):
    save_model(model, path)
    joblib.dump(data[4], SCALER_PATH)  # on sauvegarde aussi le scaler
    return path


@task(name="load-model")
def load_model_task(path=MODEL_PATH):
    return load_model(path)


@task(name="evaluate-model")
def evaluate_model_task(model, data):
    X_train, X_test, y_train, y_test, scaler = data
    return evaluate_model(model, X_test, y_test)


@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    code_quality()
    code_security()
    unit_tests()


@flow(name="train")
def train_flow():
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model, data)
    return model


@flow(name="evaluate")
def evaluate_flow():
    data = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, data)


@flow(name="all")
def all_flow():
    code_flow()
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model, data)
    return evaluate_model_task(model, data)


if __name__ == "__main__":
    import argparse

    FLOWS = {
        "all": all_flow,
        "train": train_flow,
        "code": code_flow,
        "entrainement": train_flow,
        "evaluate": evaluate_flow,
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()

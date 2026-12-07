import subprocess  # nosec
import sys

import joblib
from prefect import flow, task, get_run_logger

from model_pipeline import (
    evaluate_model,
    load_model,
    log_run,
    prepare_data,
    save_model,
    train_model,
)

ZIP_PATH = "adult.zip"
MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]

IMAGE_NAME = "assiarazgui"
DOCKER_USER = "assiarazgui"
REMOTE_IMAGE = f"{DOCKER_USER}/{IMAGE_NAME}:latest"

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
    results = evaluate_model(model, X_test, y_test)
    log_run(model, results, SCALER_PATH)
    return results


@task(name="launch-api")
def launch_api(host="0.0.0.0", port=8000):
    """Lance l'API FastAPI (bloquant, Ctrl+C pour arrêter)."""
    logger = get_run_logger()
    logger.info("Démarrage de l'API sur http://%s:%s/docs", host, port)
    cmd = [sys.executable, "-m", "uvicorn", "app:app", "--host", host, "--port", str(port)]
    subprocess.run(cmd, check=True)  # nosec


@task(name="mlflow-ui")
def launch_mlflow_ui(host="0.0.0.0", port=5000):
    """Lance l'interface MLflow (bloquant, Ctrl+C pour arrêter)."""
    logger = get_run_logger()
    logger.info("Interface MLflow sur http://127.0.0.1:%s", port)
    cmd = [
        sys.executable, "-m", "mlflow", "ui",
        "--backend-store-uri", "sqlite:///mlflow.db",
        "--host", host, "--port", str(port),
    ]
    subprocess.run(cmd, check=True)  # nosec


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
@task(name="train-and-log")
def train_and_log_task(data, model_type, k=5):
    X_train, X_test, y_train, y_test, scaler = data
    model = train_model(X_train, y_train, model_type=model_type, k=k)
    results = evaluate_model(model, X_test, y_test)
    log_run(model, results, SCALER_PATH)
    return results


@flow(name="compare")
def compare_flow():
    data = prepare_data_task()
    joblib.dump(data[4], SCALER_PATH)  # scaler loggé comme artefact
    configs = [
        ("gb", 5),
        ("knn", 3),
        ("knn", 5),
        ("knn", 11),
    ]
    for model_type, k in configs:
        train_and_log_task(data, model_type=model_type, k=k)

@flow(name="evaluate")
def evaluate_flow():
    data = prepare_data_task()
    model = load_model_task()
    return evaluate_model_task(model, data)


@flow(name="api")
def api_flow():
    launch_api()


@flow(name="mlflow")
def mlflow_flow():
    launch_mlflow_ui()


@flow(name="all")
def all_flow():
    code_flow()
    data = prepare_data_task()
    model = train_model_task(data)
    save_model_task(model, data)
    return evaluate_model_task(model, data)

@task(name="docker-build")
def docker_build():
    run_cmd(["docker", "build", "-t", IMAGE_NAME, "."])


@task(name="docker-tag")
def docker_tag():
    run_cmd(["docker", "tag", IMAGE_NAME, REMOTE_IMAGE])


@task(name="docker-push")
def docker_push():
    run_cmd(["docker", "push", REMOTE_IMAGE])


@task(name="docker-run")
def docker_run(port=8001):
    run_cmd(["docker", "rm", "-f", "api-container"])
    run_cmd(["docker", "run", "-d", "--name", "api-container",
             "-p", f"{port}:8000", IMAGE_NAME])


@flow(name="cd")
def cd_flow():
    docker_build()
    docker_tag()
    docker_push()
    docker_run()


if __name__ == "__main__":
    import argparse

    FLOWS = {
        "all": all_flow,
        "train": train_flow,
        "code": code_flow,
        "entrainement": train_flow,
        "evaluate": evaluate_flow,
	"cd": cd_flow,
        "api": api_flow,
        "mlflow": mlflow_flow,
	"compare": compare_flow,


    }
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()

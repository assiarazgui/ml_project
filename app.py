"""API REST FastAPI exposant la fonction predict() - Adult Income."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

app = FastAPI(title="Adult Income API", version="1.0")

model = load_model(MODEL_PATH)
scaler = load_model(SCALER_PATH)
print("Model loaded from", MODEL_PATH)


class Features(BaseModel):
    age: int = Field(..., ge=17, le=120, examples=[45])
    workclass: str = Field(..., examples=["Private"])
    education_num: int = Field(..., ge=1, le=16, examples=[14])
    marital_status: str = Field(..., examples=["Married-civ-spouse"])
    occupation: str = Field(..., examples=["Exec-managerial"])
    relationship: str = Field(..., examples=["Husband"])
    race: str = Field(..., examples=["White"])
    sex: str = Field(..., examples=["Male"])
    capital_gain: float = Field(0, ge=0, examples=[0])
    capital_loss: float = Field(0, ge=0, examples=[0])
    hours_per_week: int = Field(..., ge=1, le=99, examples=[50])
    native_country: str = Field(..., examples=["United-States"])


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_route(features: Features):
    """Prédit si le revenu annuel dépasse 50K.

    Args:
        features (Features): caractéristiques de la personne.

    Returns:
        dict: prediction (0/1), label et probability.

    Raises:
        HTTPException: 400 si les données sont invalides, 500 sinon.
    """
    try:
        return predict(model, scaler, features.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {e}")

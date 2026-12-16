import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

FEATURES = ["air_temp_k","process_temp_k","rotational_speed_rpm","torque_nm","tool_wear_min"]
app = FastAPI()
model = joblib.load("model.joblib")


class Machine(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(m: Machine):
    X = pd.DataFrame([m.model_dump()])[FEATURES]
    return {"prediction": int(model.predict(X)[0]),
            "failure_probability": float(model.predict_proba(X)[0][1])}

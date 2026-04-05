from fastapi import FastAPI
import joblib

app = FastAPI()

modelo = joblib.load("modelo_desercion.pkl")

@app.get("/")
def home():
    return {"mensaje": "API de predicción de deserción activa"}

@app.post("/predict")
def predict(edad: int, promedio: float, asistencia: float):
    datos = [[edad, promedio, asistencia]]
    prediccion = modelo.predict(datos)[0]

    riesgo = "Alto riesgo de deserción" if prediccion == 1 else "Bajo riesgo"

    return {
        "prediccion": int(prediccion),
        "riesgo": riesgo
    }
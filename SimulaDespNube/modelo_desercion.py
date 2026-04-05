import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Dataset simulado
data = {
    "edad": [18, 19, 20, 21, 22, 23, 24, 25],
    "promedio": [9, 8, 7, 6, 5, 6, 7, 5],
    "asistencia": [90, 85, 80, 70, 60, 65, 75, 50],
    "desercion": [0, 0, 0, 1, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

X = df[["edad", "promedio", "asistencia"]]
y = df["desercion"]

# Dividir datos
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Modelo de clasificación
modelo = RandomForestClassifier()
modelo.fit(X_train, y_train)

# Guardar modelo
joblib.dump(modelo, "modelo_desercion.pkl")

print("Modelo de deserción entrenado")
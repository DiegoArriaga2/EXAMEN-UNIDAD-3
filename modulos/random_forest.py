import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

VARIABLES = ["distancia_km", "peso_kg", "trafico", "preparacion_horas", "paquetes"]

def entrenar_random_forest():
    os.makedirs("modelos", exist_ok=True)
    os.makedirs("static", exist_ok=True)

    df = pd.read_csv("datos/envios_logistica.csv")
    X = df[VARIABLES]
    y = df["retraso"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    modelo = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)

    acc = round(accuracy_score(y_test, pred) * 100, 2)
    prec = round(precision_score(y_test, pred, zero_division=0) * 100, 2)
    rec = round(recall_score(y_test, pred, zero_division=0) * 100, 2)
    f1 = round(f1_score(y_test, pred, zero_division=0) * 100, 2)

    matriz = confusion_matrix(y_test, pred, labels=[0, 1])

    # Guardar gráfica de matriz de confusión en static/ para Flask
    plt.figure(figsize=(6, 4))
    plt.imshow(matriz, cmap="Blues")
    plt.title("Matriz de Confusión - Random Forest")
    plt.xlabel("Predicción")
    plt.ylabel("Valor Real")
    plt.xticks([0, 1], ["A tiempo (0)", "Retrasado (1)"])
    plt.yticks([0, 1], ["A tiempo (0)", "Retrasado (1)"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, f"{matriz[i, j]:,}", ha="center", va="center", color="black")
    plt.tight_layout()
    plt.savefig("static/matriz_confusion.png")
    plt.close()

    joblib.dump(modelo, "modelos/random_forest.joblib")

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "imagen": "matriz_confusion.png"
    }

def predecir_envio(distancia, peso, trafico, preparacion, paquetes):
    modelo = joblib.load("modelos/random_forest.joblib")
    entrada = pd.DataFrame([[distancia, peso, trafico, preparacion, paquetes]], columns=VARIABLES)
    pred = int(modelo.predict(entrada)[0])
    prob = round(float(modelo.predict_proba(entrada)[0][1]) * 100, 2)
    return pred, prob
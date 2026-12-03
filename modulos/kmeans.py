import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

VARIABLES = ["distancia_km", "peso_kg", "trafico", "preparacion_horas", "paquetes"]

def ejecutar_kmeans():
    os.makedirs("modelos", exist_ok=True)
    os.makedirs("static", exist_ok=True)

    df = pd.read_csv("datos/envios_logistica.csv")
    escalador = StandardScaler()
    X_escalado = escalador.fit_transform(df[VARIABLES])

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_escalado)

    conteo = df["cluster"].value_counts().sort_index().to_dict()
    perfil = df.groupby("cluster")[VARIABLES + ["retraso"]].mean().round(2)
    perfil["porcentaje_retraso"] = (df.groupby("cluster")["retraso"].mean() * 100).round(2)

    # Gráfica de dispersión con muestra de 15,000 envíos
    muestra = df.sample(15000, random_state=42)
    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(muestra["distancia_km"], muestra["peso_kg"], c=muestra["cluster"], cmap="viridis", alpha=0.5)
    plt.colorbar(scatter, label="Clúster")
    plt.xlabel("Distancia (km)")
    plt.ylabel("Peso (kg)")
    plt.title("Segmentación de Envíos (K-Means - 3 Clústeres)")
    plt.tight_layout()
    plt.savefig("static/segmentacion_kmeans.png")
    plt.close()

    joblib.dump(kmeans, "modelos/kmeans.joblib")
    joblib.dump(escalador, "modelos/escalador.joblib")

    return {
        "conteo": conteo,
        "perfil_html": perfil.to_html(classes="table table-sm table-bordered"),
        "imagen": "segmentacion_kmeans.png"
    }
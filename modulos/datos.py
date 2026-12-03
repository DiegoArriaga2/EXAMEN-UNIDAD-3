import os
import numpy as np
import pandas as pd

def generar_datos(total_envios=1_000_000):
    os.makedirs("datos", exist_ok=True)
    np.random.seed(42)

    distancia_km = np.random.uniform(1, 1500, total_envios)
    peso_kg = np.random.uniform(0.1, 40, total_envios)
    trafico = np.random.randint(1, 11, total_envios)
    preparacion_horas = np.random.uniform(0.1, 12, total_envios)
    paquetes = np.random.randint(1, 21, total_envios)

    puntuacion = (
        -3.8
        + 0.85 * (distancia_km / 100)
        + 0.32 * (trafico - 5)
        + 0.55 * (preparacion_horas - 2)
        + 0.08 * ((peso_kg - 20) / 5)
        + 0.18 * (paquetes - 2)
    )
    probabilidad = 1 / (1 + np.exp(-puntuacion))
    retraso = (np.random.random(total_envios) < probabilidad).astype(int)

    df = pd.DataFrame({
        "distancia_km": np.round(distancia_km, 2),
        "peso_kg": np.round(peso_kg, 2),
        "trafico": trafico,
        "preparacion_horas": np.round(preparacion_horas, 2),
        "paquetes": paquetes,
        "retraso": retraso
    })

    df.to_csv("datos/envios_logistica.csv", index=False)

    return {
        "total": len(df),
        "primeros_5": df.head(5).to_dict(orient="records"),
        "resumen": df.describe().round(2).to_html(classes="table table-sm table-bordered"),
        "conteo_retraso": df["retraso"].value_counts().to_dict()
    }
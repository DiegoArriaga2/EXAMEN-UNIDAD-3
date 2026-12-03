from flask import Flask, render_template, request
from modulos.datos import generar_datos
from modulos.random_forest import entrenar_random_forest, predecir_envio
from modulos.kmeans import ejecutar_kmeans
from modulos.cnn import entrenar_cnn

app = Flask(__name__)

# Guardamos los resultados en memoria para mostrarlos en la interfaz
estado = {
    "datos": None,
    "rf": None,
    "prediccion_manual": None,
    "kmeans": None,
    "cnn": None
}

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        accion = request.form.get("accion")

        if accion == "generar_datos":
            estado["datos"] = generar_datos(1_000_000)

        elif accion == "entrenar_rf":
            if estado["datos"] is None:
                estado["datos"] = generar_datos(1_000_000)
            estado["rf"] = entrenar_random_forest()

        elif accion == "predecir_rf":
            pred, prob = predecir_envio(
                float(request.form["distancia"]),
                float(request.form["peso"]),
                int(request.form["trafico"]),
                float(request.form["preparacion"]),
                int(request.form["paquetes"])
            )
            estado["prediccion_manual"] = {"retraso": pred, "probabilidad": prob}

        elif accion == "ejecutar_kmeans":
            if estado["datos"] is None:
                estado["datos"] = generar_datos(1_000_000)
            estado["kmeans"] = ejecutar_kmeans()

        elif accion == "entrenar_cnn":
            indice = int(request.form.get("indice_img", 0))
            estado["cnn"] = entrenar_cnn(epocas=3, indice_prueba=indice)

    return render_template("index.html", estado=estado)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
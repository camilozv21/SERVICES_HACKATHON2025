# main.py
from flask import Flask, jsonify, request
import os
import requests
import pandas as pd
import numpy as np
from lightkurve import search_lightcurve
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
from google.cloud import storage
import logging

# Configuración básica de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Inicialización de la aplicación Flask
app = Flask(__name__)

# -----------------------------
# CONFIGURACIÓN Y MODELO (Inicialización Global)
# -----------------------------
CLASSES = ["APC", "FP", "FA", "CP"]
MODEL_PATH = "/tmp/lightcurve_cnn.h5"

def download_model():
    """Descarga el modelo desde GCS a la ubicación temporal /tmp."""
    try:
        if os.path.exists(MODEL_PATH):
            logger.info("Modelo ya existe en /tmp, saltando descarga.")
            return

        logger.info(f"Iniciando descarga del modelo a {MODEL_PATH}...")
        client = storage.Client()
        bucket = client.bucket("models_space_wanderers")
        blob = bucket.blob("lightcurve_cnn.h5")
        blob.download_to_filename(MODEL_PATH)
        logger.info("✅ Modelo descargado y listo.")
    except Exception as e:
        logger.error(f"❌ ERROR al descargar el modelo desde GCS: {e}")
        # Es vital que el contenedor sepa que falló si esto pasa
        raise RuntimeError("Fallo crítico: No se pudo descargar el modelo.")

# Ejecución de inicialización global
try:
    download_model()
    model = load_model(MODEL_PATH)
    encoder = LabelEncoder().fit(CLASSES)
    
    # Prueba de carga y predicción
    dummy_input = np.random.rand(1, 5000, 1).astype(np.float32)
    dummy_pred = model.predict(dummy_input, verbose=0)
    logger.info("✅ Modelo cargado correctamente y predice sin errores.")
    
except Exception as e:
    logger.error(f"❌ ERROR al cargar o probar el modelo: {e}")
    raise
    

# -----------------------------
# LÓGICA DE CURVAS DE LUZ (Funciones de soporte)
# -----------------------------
def get_lightcurves(obj_id, source, n_points=5000):
    logger.info(f'🔍 [LC] Buscando {obj_id} (Fuente: {source})')
    try:
        # ... (Tu lógica de lightkurve, sin cambios) ...
        # (He simplificado los logs internos para evitar saturar, usando el nuevo logger)

        if source == "TC":
            search = search_lightcurve(f"TIC {obj_id}", mission="TESS", author="TESS-SPOC", cadence="long")
        elif source == "PS":
            search = search_lightcurve(obj_id, mission="TESS", author="TESS-SPOC", cadence="long")
        else:
            return []

        if len(search) == 0:
            logger.warning(f'⚠️ [LC] No se encontraron datos para {obj_id}.')
            return []

        results = []
        downloaded_lcs = search.download_all()
        logger.info(f'⬇️ [LC] Curvas de luz descargadas: {len(downloaded_lcs)}')

        for lc in downloaded_lcs:
            if lc is None or "pdcsap_flux" not in lc.columns:
                continue

            flux = lc["pdcsap_flux"].value
            flux = flux[~np.isnan(flux)]
            
            if len(flux) < n_points:
                continue
            
            flux = flux[:n_points]
            flux = (flux - np.mean(flux)) / np.std(flux)
            results.append({
                "flux": flux.reshape(-1, 1),
                "sector": getattr(lc, "sector", None)
            })
        
        logger.info(f'🎯 [LC] Total de curvas listas para predecir: {len(results)}')
        return results

    except Exception as e:
        logger.error(f"❌ [LC_ERROR] Fallo en el procesamiento de {obj_id}. Causa: {e}")
        return []


def predict_objects(obj_ids, source):
    predictions = []
    logger.info(f"🚀 [PREDICT] Iniciando predicción para {len(obj_ids)} objetos.")

    for obj_id in obj_ids:
        curves = get_lightcurves(obj_id, source, 5000)
        if not curves:
            predictions.append({
                "object_id": obj_id,
                "prediction": "no_data"
            })
            continue

        for lc in curves:
            X = np.expand_dims(lc["flux"], axis=0)
            # Ya comprobamos que el shape es (1, 5000, 1) y es correcto
            probs = model.predict(X, verbose=0) 
            pred = encoder.inverse_transform([np.argmax(probs)])[0]
            predictions.append({
                "object_id": obj_id,
                "sector": lc["sector"],
                "prediction": pred
            })

    return predictions

# -----------------------------
# ENDPOINTS DE FLASK
# -----------------------------

@app.route("/", methods=['GET'])
def home():
    return jsonify({"status": "ok", "service": "Lightcurve Prediction API"})


@app.route("/get_data", methods=['POST'])
def get_data_endpoint():
    """Maneja la solicitud de predicción usando datos del Exoplanet Archive."""
    body = request.get_json(silent=True)

    if not body:
         return jsonify({"error": "Petición JSON inválida"}), 400

    query = body.get("query")
    source = body.get("source")

    if not query or not source:
        return jsonify({"error": "Faltan parámetros: query o source"}), 400

    logger.info(f"⚙️ [API] Solicitud /get_data. Query: {query}, Source: {source}")
    
    # 1️⃣ Llamado al Exoplanet Archive
    url = f"https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query={query}&format=json"
    try:
        response = requests.get(url, timeout=30)
        if response.status_code != 200:
            return jsonify({"error": f"Fallo al obtener datos del Exoplanet Archive. Código: {response.status_code}"}), 500

        df = pd.DataFrame(response.json())
    except requests.exceptions.RequestException as e:
        logger.error(f"Error de conexión con Exoplanet Archive: {e}")
        return jsonify({"error": "Error de conexión o timeout con Exoplanet Archive"}), 500


    if df.empty:
        logger.info("⚠️ Exoplanet Archive devolvió una lista vacía.")
        return jsonify({"message": "No se encontraron registros"}), 200

    # 2️⃣ Obtener lista de IDs según la fuente
    if source == "PS":
        obj_ids = df["pl_name"].astype(str).tolist()
    else:
        obj_ids = df["tid"].astype(str).tolist()

    # 3️⃣ Obtener predicciones
    preds = predict_objects(obj_ids, source)
    df_preds = pd.DataFrame(preds)

    # 5️⃣ Responder JSON
    return jsonify(df_preds.to_dict(orient="records"))

# Si decides ejecutar el script directamente (localmente), usa el bloque if __name__
if __name__ == '__main__':
    # Cloud Run usa la variable de entorno PORT, si no existe usa 8080
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port)
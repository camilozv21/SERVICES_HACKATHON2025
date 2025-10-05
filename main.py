import functions_framework
from flask import jsonify
import requests
import pandas as pd
import numpy as np
from lightkurve import search_lightcurve
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
from google.cloud import storage
# -----------------------------
# CONFIGURACIÓN
# -----------------------------

CLASSES = ["APC", "FP", "FA", "CP"]

def download_model(bucket_name, source_blob_name, destination_file_name):
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)
    blob.download_to_filename(destination_file_name)
    print(f"✅ Modelo descargado a {destination_file_name}")

MODEL_PATH = "/tmp/lightcurve_cnn.h5"
download_model("models_space_wanderers", "lightcurve_cnn.h5", MODEL_PATH)
model = load_model(MODEL_PATH)

# -----------------------------
# FUNCIÓN PARA EXTRAER CURVAS
# -----------------------------
def get_lightcurves(obj_id, source, n_points=5000):
    try:
        if source == "TC":  # TIC catalog
            search = search_lightcurve(f"TIC {obj_id}", mission="TESS", author="TESS-SPOC", cadence="long")
        elif source == "PS":  # Planet Search (TOI)
            search = search_lightcurve(obj_id, mission="TESS", author="TESS-SPOC", cadence="long")
        else:
            #print(f"⚠️ Fuente desconocida: {source}")
            return []

        if len(search) == 0:
            #print(f"⚠️ No se encontró curva para {obj_id}")
            return []

        # Descargar todas las curvas
        lcs = [lc.download() for lc in search]

        results = []
        for lc in lcs:
            if lc is None or "pdcsap_flux" not in lc.columns:
                continue

            flux = lc["pdcsap_flux"].value
            flux = flux[~np.isnan(flux)]
            if len(flux) < n_points:
                continue

            flux = flux[:n_points]
            flux = (flux - np.mean(flux)) / np.std(flux)

            # obtener sector si está disponible
            sector = getattr(lc, "sector", None)
            results.append({"flux": flux.reshape(-1, 1), "sector": sector})

        return results

    except Exception as e:
        print(f"⚠️ Error con {obj_id}: {e}")
        return []

# -----------------------------
# FUNCIÓN PARA PREDICCIÓN
# -----------------------------
def predict_objects(obj_ids, source):
    encoder = LabelEncoder()
    encoder.fit(CLASSES)
    results = []

    for obj_id in obj_ids:
        lightcurves = get_lightcurves(obj_id, source)
        for lc_data in lightcurves:
            flux = lc_data["flux"]
            sector = lc_data["sector"]

            X_input = np.expand_dims(flux, axis=0)
            print(X_input.shape)
            print(X_input) 
            probs = model.predict(X_input, verbose=0)
            pred_class = encoder.inverse_transform([np.argmax(probs)])[0]
            print(pred_class)
            # 🔹 Convertimos explícitamente a string normal
            results.append([str(obj_id), sector, str(pred_class)])

    return results

# Healthcheck
@functions_framework.http

def predict_lightcurve(request):
    """Entry point de Cloud Run"""
    path = request.path

    if path == "/train":
        return jsonify({"status": "ok"})

    elif path == "/get_data":
        # Se obtienen parámetros
        body = request.get_json(silent=True) or {}
        print("BODY:", body)

        consulta = body.get("query")
        fuente = body.get("source")
        #N_POINTS = body.get("npoints")
        opt_ft = body.get("optional_filters", [])

        print("Consulta:", consulta)
        print("Source:", fuente)
        print("Optional Filters:", opt_ft)
        
        # Se realiza llamado a API 
        call = f"https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query={consulta}&format=json"
        print(call)
        response = requests.get(call)
        # Se valida response
        if response.status_code == 200:
            response = response.json() 
            df_response = pd.DataFrame(response)

            if fuente == 'PS':
                obj_ids = df_response['pl_name']
            else:
                obj_ids = df_response['tid']
            print(obj_ids)
            print('list', obj_ids.to_list())
            print('str', obj_ids.astype(str).to_list())
            predictions = predict_objects(obj_ids.astype(str).to_list(), fuente)
            print('predict', predictions)
            #df_response['predictions'] = predictions
            
            return jsonify(df_response.to_dict(orient="records"))
        else:
            return jsonify({"Status": "No records"})

    elif path == "/predict":
        data = request.get_json(silent=True) or {}
        result = {"prediction": "exoplanet_detected", "input": data}
        return jsonify(result)

    else:
        return jsonify({"error": "Not Found"}), 404



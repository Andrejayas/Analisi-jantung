from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# ── CORS headers ──────────────────────────────────────────────────────────────
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

# ── Load model & scaler ───────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "model_knn_jantung.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler_jantung.pkl")

model  = joblib.load(MODEL_PATH)  if os.path.exists(MODEL_PATH)  else None
scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None

# ── Mapping dictionaries (Bahasa Indonesia → numeric) ─────────────────────────
YES_NO_MAP = {"Ya": 1, "Tidak": 0}

SEX_MAP = {"Laki-laki": 1, "Perempuan": 0}

AGE_MAP = {
    "18-24": 0, "25-29": 1, "30-34": 2, "35-39": 3,
    "40-44": 4, "45-49": 5, "50-54": 6, "55-59": 7,
    "60-64": 8, "65-69": 9, "70-74": 10, "75-79": 11,
    "80 atau lebih": 12,
}

RACE_MAP = {
    "Amerika Asli/Alaska": 0,
    "Asia": 1,
    "Kulit Hitam": 2,
    "Hispanik": 3,
    "Lainnya": 4,
    "Kulit Putih": 5,
}

GEN_HEALTH_MAP = {
    "Sangat Baik": 0,
    "Kurang": 1,
    "Baik": 2,
    "Buruk": 3,
    "Cukup Baik": 4,
}

DIABETIC_MAP = {
    "Tidak": 0,
    "Tidak (borderline)": 1,
    "Ya": 2,
    "Ya (kehamilan)": 3,
}

# ── Health recommendations ────────────────────────────────────────────────────
RECOMMENDATIONS_LOW = [
    "✅ Pertahankan gaya hidup sehat Anda saat ini.",
    "🥗 Konsumsi makanan bergizi seimbang setiap hari.",
    "🏃 Lakukan aktivitas fisik minimal 30 menit sehari.",
    "💤 Jaga kualitas tidur 7–9 jam per malam.",
    "🩺 Lakukan pemeriksaan kesehatan rutin setiap tahun.",
]

RECOMMENDATIONS_HIGH = [
    "⚠️ Segera konsultasikan hasil ini ke dokter spesialis jantung.",
    "🚭 Hindari rokok dan paparan asap rokok.",
    "🍎 Kurangi konsumsi garam, lemak jenuh, dan makanan olahan.",
    "🏥 Pantau tekanan darah, kolesterol, dan gula darah secara rutin.",
    "💊 Ikuti anjuran medis dan jangan lewatkan jadwal pengobatan.",
    "🧘 Kelola stres dengan meditasi, yoga, atau aktivitas relaksasi.",
]

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return jsonify({}), 200

    if model is None or scaler is None:
        return jsonify({
            "success": False,
            "error": "Model atau scaler tidak ditemukan. Pastikan file .pkl tersedia.",
        }), 500

    try:
        data = request.get_json(force=True)

        # Build feature vector (17 features, same order as training)
        features = [
            float(data.get("BMI", 0)),
            YES_NO_MAP.get(data.get("Smoking", "Tidak"), 0),
            YES_NO_MAP.get(data.get("AlcoholDrinking", "Tidak"), 0),
            YES_NO_MAP.get(data.get("Stroke", "Tidak"), 0),
            float(data.get("PhysicalHealth", 0)),
            float(data.get("MentalHealth", 0)),
            YES_NO_MAP.get(data.get("DiffWalking", "Tidak"), 0),
            SEX_MAP.get(data.get("Sex", "Laki-laki"), 0),
            AGE_MAP.get(data.get("AgeCategory", "18-24"), 0),
            RACE_MAP.get(data.get("Race", "Kulit Putih"), 0),
            DIABETIC_MAP.get(data.get("Diabetic", "Tidak"), 0),
            YES_NO_MAP.get(data.get("PhysicalActivity", "Ya"), 0),
            GEN_HEALTH_MAP.get(data.get("GenHealth", "Baik"), 0),
            float(data.get("SleepTime", 7)),
            YES_NO_MAP.get(data.get("Asthma", "Tidak"), 0),
            YES_NO_MAP.get(data.get("KidneyDisease", "Tidak"), 0),
            YES_NO_MAP.get(data.get("SkinCancer", "Tidak"), 0),
        ]

        X = np.array(features).reshape(1, -1)
        X_scaled = scaler.transform(X)

        prediction = int(model.predict(X_scaled)[0])
        probabilities = model.predict_proba(X_scaled)[0]
        risk_prob = float(probabilities[1]) if len(probabilities) > 1 else float(prediction)
        risk_percent = round(risk_prob * 100, 1)

        recommendations = RECOMMENDATIONS_HIGH if prediction == 1 else RECOMMENDATIONS_LOW

        return jsonify({
            "success": True,
            "prediction": prediction,
            "probability": risk_percent,
            "label": "Berisiko Penyakit Jantung" if prediction == 1 else "Tidak Berisiko Penyakit Jantung",
            "recommendations": recommendations,
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
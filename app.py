from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# --- Load model and scaler ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model_knn_jantung.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler_jantung.pkl')

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

LABEL_MAP = {
    0: "Tidak Berisiko Penyakit Jantung",
    1: "Berisiko Penyakit Jantung"
}

FEATURE_ORDER = [
    'BMI', 'Smoking', 'AlcoholDrinking', 'Stroke',
    'PhysicalHealth', 'MentalHealth', 'DiffWalking', 'Sex',
    'AgeCategory', 'Race', 'Diabetic', 'PhysicalActivity',
    'GenHealth', 'SleepTime', 'Asthma', 'KidneyDisease', 'SkinCancer'
]


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'Data tidak ditemukan'}), 400

        features = []
        for key in FEATURE_ORDER:
            val = data.get(key)
            if val is None:
                return jsonify({'error': f'Field "{key}" tidak ditemukan'}), 400
            features.append(float(val))

        features_array = np.array([features])
        features_scaled = scaler.transform(features_array)
        prediction = model.predict(features_scaled)[0]

        # Try to get probability if model supports it
        risk_percentage = None
        try:
            proba = model.predict_proba(features_scaled)[0]
            risk_percentage = round(float(proba[1]) * 100, 1)
        except Exception:
            risk_percentage = 100 if int(prediction) == 1 else 0

        result = {
            'prediction': int(prediction),
            'label': LABEL_MAP[int(prediction)],
            'risk_percentage': risk_percentage
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)

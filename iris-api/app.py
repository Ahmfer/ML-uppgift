from flask import Flask, request, jsonify
import joblib
import numpy as np
import os
import logging


logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

app = Flask(__name__)


MODEL_FILE = os.path.join('outputs', 'iris_random_forest.joblib')
SCALER_FILE = os.path.join('outputs', 'scaler.joblib')
METADATA_FILE = os.path.join('outputs', 'metadata.joblib')


missing = [f for f in (MODEL_FILE, SCALER_FILE, METADATA_FILE) if not os.path.exists(f)]
if missing:

    raise FileNotFoundError(
        "Följande filer saknas: {}\n"
        "Kör först ditt träningsscript/notebook som sparar modell och scaler i mappen 'outputs/'."
        .format(', '.join(missing))
    )


model = joblib.load(MODEL_FILE)
scaler = joblib.load(SCALER_FILE)
metadata = joblib.load(METADATA_FILE)


feature_names = list(metadata.get('feature_names', ['sepal length (cm)','sepal width (cm)','petal length (cm)','petal width (cm)']))
target_names = list(metadata.get('target_names', ['class_0','class_1','class_2']))

@app.route('/')
def home():
    """Enkelt startsvar som visar hur API:t används."""
    return jsonify({
        'message': 'Iris prediction API (nybörjarvänlig)',
        'predict_endpoint': '/predict (POST, JSON: {"features": [f1, f2, f3, f4]})',
        'feature_order': feature_names
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Förväntar JSON:
      { "features": [sepal_length, sepal_width, petal_length, petal_width] }
    Returnerar prediktion och sannolikheter för varje klass.
    """
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({'error': 'Ingen JSON-body hittades. Skicka Content-Type: application/json och en giltig JSON.'}), 400

    if 'features' not in data:
        return jsonify({'error': 'JSON måste innehålla nyckeln "features". Exempel: {"features":[5.1,3.5,1.4,0.2]}'}), 400

    features = data['features']

    expected_len = len(feature_names)
    if not isinstance(features, (list, tuple)) or len(features) != expected_len:
        return jsonify({
            'error': f'features måste vara en lista med exakt {expected_len} numeriska värden.',
            'feature_order': feature_names
        }), 400

    try:
        x = np.array(features, dtype=float).reshape(1, -1)
    except Exception as e:
        logging.exception("Konverteringsfel")
        return jsonify({'error': 'features kunde inte omvandlas till nummer.', 'details': str(e)}), 400

    try:
        x_scaled = scaler.transform(x)
    except Exception as e:
        logging.exception("Skalningsfel")
        return jsonify({'error': 'Fel vid skalning av features.', 'details': str(e)}), 500


    try:
        pred_idx = int(model.predict(x_scaled)[0])
        proba = model.predict_proba(x_scaled)[0].tolist() if hasattr(model, "predict_proba") else None
    except Exception as e:
        logging.exception("Prediktionsfel")
        return jsonify({'error': 'Fel vid prediktion.', 'details': str(e)}), 500

    prob_by_class = {}
    if proba is not None:
        for i, p in enumerate(proba):
            name = target_names[i] if i < len(target_names) else f'class_{i}'
            prob_by_class[name] = float(p)

    response = {
        'predicted_class_index': pred_idx,
        'predicted_class_name': target_names[pred_idx] if pred_idx < len(target_names) else str(pred_idx),
        'probabilities': prob_by_class,
        'feature_order': feature_names
    }

    # Logga det vi returnerar
    logging.info("Prediktion klar: %s", response)

    return jsonify(response), 200

if __name__ == '__main__':

    app.run(host='127.0.0.1', port=5000, debug=False)

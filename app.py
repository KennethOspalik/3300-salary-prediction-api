# =========================================================
# Salary Prediction API - Kenny Ospalik
# =========================================================

from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load your trained model (.ml file you created in Jupyter)
model = joblib.load("salary_predict_model.ml")

# ---------------------------------------------------------
# Home route (shows your name)
# ---------------------------------------------------------
@app.route('/')
def home():
    return """
    <h1>Salary Prediction API</h1>
    <p>BAIS:3300 - Digital Product Development</p>
    <p><b>Kenny Ospalik</b></p>
    """

# ---------------------------------------------------------
# Predict route (handles POST request from Postman)
# ---------------------------------------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON input from request
        data = request.get_json(force=True)
        # Convert to DataFrame
        input_data = pd.DataFrame([data])
        # Make prediction
        prediction = model.predict(input_data)
        # Extract numeric value safely
        salary = float(prediction.item())
        # Return result as JSON
        return jsonify({"predicted_salary": round(salary, 2)})
    except Exception as e:
        return jsonify({"error": str(e)})

# ---------------------------------------------------------
# Run the server
# ---------------------------------------------------------
if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5002, debug=True)

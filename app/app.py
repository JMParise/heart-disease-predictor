from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model + scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# HOME PAGE
@app.route("/")
def home():
    return render_template("index.html")

# PREDICTION ROUTE
@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [
            float(request.form["age"]),
            float(request.form["sex"]),
            float(request.form["cp"]),
            float(request.form["trestbps"]),
            float(request.form["chol"]),
            float(request.form["fbs"]),
            float(request.form["restecg"]),
            float(request.form["thalach"]),
            float(request.form["exang"]),
            float(request.form["oldpeak"]),
            float(request.form["slope"]),
            float(request.form["ca"]),
            float(request.form["thal"])
        ]

        # Convert to numpy
        input_data = np.array([features])

        # Scale (same as training)
        input_scaled = scaler.transform(input_data)

        # Predict
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        output = "Heart Disease DETECTED" if prediction == 1 else "No Heart Disease"

        return render_template(
            "index.html",
            prediction_text=output,
            probability_text=f"Model confidence: {probability:.2f}"
        )

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)

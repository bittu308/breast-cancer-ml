from flask import Flask, render_template, request
import pandas as pd
import pickle
from sklearn.datasets import load_breast_cancer

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Load dataset for feature names + sample data
data = load_breast_cancer()
feature_names = data.feature_names
sample_data = data.data[0]   # first row for auto-fill

@app.route("/")
def home():
    return render_template("index.html",
                           feature_names=feature_names,
                           sample_data=sample_data)

@app.route("/predict", methods=["POST"])
def predict():
    features = [float(request.form[name]) for name in feature_names]

    final_input = pd.DataFrame([features], columns=feature_names)
    scaled_input = scaler.transform(final_input)

    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0][prediction]

    if prediction == 1:
        result = "⚠ Cancerous (Malignant Tumor)"
        color = "red"
    else:
        result = "✅ Not Cancerous (Benign Tumor)"
        color = "green"

    return render_template("index.html",
                           prediction_text=result,
                           probability=round(probability * 100, 2),
                           color=color,
                           feature_names=feature_names,
                           sample_data=sample_data)

if __name__ == "__main__":
    app.run(debug=True)

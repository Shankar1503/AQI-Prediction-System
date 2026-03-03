from flask import Flask, render_template, request
import pickle
import os

app = Flask(__name__)

# Load trained model
model_path = os.path.join("model", "aqi_model.pkl")
model = pickle.load(open(model_path, "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    category = None

    if request.method == "POST":
        pm25 = float(request.form["pm25"])
        pm10 = float(request.form["pm10"])
        no2 = float(request.form["no2"])

        prediction = model.predict([[pm25, pm10, no2]])[0]
        prediction = round(prediction, 2)

        if prediction <= 50:
            category = "Good"
        elif prediction <= 100:
            category = "Moderate"
        elif prediction <= 200:
            category = "Poor"
        else:
            category = "Very Poor"

    return render_template("index.html", prediction=prediction, category=category)

if __name__ == "__main__":
    app.run(debug=True)
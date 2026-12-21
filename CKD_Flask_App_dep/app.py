from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model
model = pickle.load(open("models/finized_Capstone_Random_Forest.sav", "rb"))

# Load scaler
#scaler = pickle.load(open("models/scaler.pkl", "rb"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    Systolic_BP_mmHg = float(request.form["Systolic_BP_mmHg"])
    Diastolic_BP_mmHg = float(request.form["Diastolic_BP_mmHg"])
    Heart_Rate_bpm = float(request.form["Heart_Rate_bpm"])
    BP_Category = float(request.form["BP_Category"])
    
    data = pd.DataFrame(
    np.array([[Systolic_BP_mmHg,Diastolic_BP_mmHg,Heart_Rate_bpm,BP_Category]]),
    columns=["Systolic_BP_mmHg","Diastolic_BP_mmHg","Heart_Rate_bpm","BP_Category"]
)


    #scaled_data = scaler.transform(data)

    prediction = model.predict(data)[0]
    if prediction == 0:
        result = "Good"
    elif prediction == 1:
        result = "Normal"
    elif prediction == 2:
        result = "Serious"
    else:
        result = "Unknown"

    return render_template("result.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)

from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)
model = pickle.load(open("student_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    sh = float(request.form['study_hours'])
    att = float(request.form['attendance'])
    ped = request.form['parental_education']   # "HighSchool","Bachelor","Master"
    gender = request.form['gender']            # "M" or "F"

    # match your training encoding
    features = {
      'StudyHours': sh,
      'Attendance': att,
      'Gender_num': 1 if gender=='F' else 0,
      'ParEd_Bachelor': 1 if ped=='Bachelor' else 0,
      'ParEd_Master': 1 if ped=='Master' else 0
    }
    X = pd.DataFrame([features])
    pred = model.predict(X)[0]
    return render_template("index.html", result=f"Predicted Exam Score: {pred:.2f}")

if __name__ == "__main__":
    app.run(debug=True)

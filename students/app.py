from flask import Flask, render_template, request
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# Dummy Training Data
X = np.array([
    [85, 4, 78],
    [60, 2, 45],
    [90, 5, 88],
    [50, 1, 40],
    [75, 3, 65]
])

y = np.array(["Pass", "Fail", "Pass", "Fail", "Pass"])

model = RandomForestClassifier()
model.fit(X, y)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    attendance = float(request.form['attendance'])
    study_hours = float(request.form['study_hours'])
    internal_marks = float(request.form['internal_marks'])

    prediction = model.predict([[attendance, study_hours, internal_marks]])

    return render_template('result.html', result=prediction[0])

if __name__ == '__main__':
    app.run(debug=True)

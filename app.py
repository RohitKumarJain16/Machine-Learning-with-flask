import numpy as np
import pandas as pd
from flask import Flask, request, render_template
from sklearn.linear_model import LogisticRegression

# Initialize a new model or load it by another method (not pickle)
model = LogisticRegression(max_iter=1000)
# (Optional: train model here or load via joblib if available)

def preprocess_input(data):
    df = pd.DataFrame([data])
    jobs = ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 
            'retired', 'self-employed', 'services', 'student', 'technician', 
            'unemployed', 'unknown']
    marital = ['divorced', 'married', 'single']
    education = ['primary', 'secondary', 'tertiary', 'unknown']

    for col in ['job', 'marital', 'education']:
        if col not in df or pd.isnull(df[col][0]):
            df[col] = ['unknown']

    for c in ['age', 'balance', 'duration', 'campaign']:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)

    for job in jobs:
        df[f'job_{job}'] = (df['job'] == job).astype(int)
    for m in marital:
        df[f'marital_{m}'] = (df['marital'] == m).astype(int)
    for edu in education:
        df[f'education_{edu}'] = (df['education'] == edu).astype(int)
    df['housing_yes'] = (df['housing'] == 'yes').astype(int)

    features = [
        'age', 'balance', 'duration', 'campaign',
        'job_blue-collar', 'job_entrepreneur', 'job_housemaid', 'job_management',
        'job_retired', 'job_self-employed', 'job_services', 'job_student', 'job_technician',
        'job_unemployed', 'job_unknown', 'marital_married', 'marital_single',
        'education_secondary', 'education_tertiary', 'education_unknown',
        'housing_yes'
    ]

    for col in features:
        if col not in df.columns:
            df[col] = 0

    return df[features]


app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')  # Or whatever you want to return


@app.route('/predict', methods=['POST'])
def predict():
    input_data = {key: request.form[key] for key in request.form}
    X = preprocess_input(input_data)
    prediction = model.predict(X)[0]
    return render_template('index.html', prediction_text="Approval: {}".format(prediction))

if __name__ == "__main__":
    app.run(debug=True)

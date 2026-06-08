from flask import Flask, request, url_for, redirect, render_template
import pickle


import numpy as np

app = Flask(__name__, template_folder='./templates', static_folder='./static')

Pkl_Filename = "rf_tuned.pkl" 
with open(Pkl_Filename, 'rb') as file:  
    model = pickle.load(file)
@app.route('/')

def hello_world():
    return render_template('home.html')

@app.route('/predict', methods=['POST','GET'])
def predict():
    try:
        age = int(request.form['age'])
        gender = int(request.form['Gender'])
        bmi = float(request.form['bmi'])
        children = int(request.form['children'])
        smoker = int(request.form['smoker'])
        region = int(request.form['region'])
    except (KeyError, ValueError):
        return render_template('op.html', pred='Please enter valid numeric values.')

    features = [age, gender, bmi, children, smoker, region]
    final = np.array([features])
    pred = model.predict(final)[0]

    if pred < 0:
        return render_template('op.html', pred='Error calculating Amount!')
    return render_template('op.html', pred='Expected amount is {0:.3f}'.format(pred))

if __name__ == '__main__':
    app.run(debug=True)
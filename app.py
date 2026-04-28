from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

app = Flask(__name__)

try:
    model = joblib.load('models/car_price_model.pkl')
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

def predict_price(features_dict):
    current_year = datetime.now().year
    years_service = current_year - features_dict['Year']
    
    input_data = pd.DataFrame([[
        features_dict['Present_Price'],
        features_dict['Kms_Driven'],
        years_service,
        features_dict['Owner'],
        features_dict['Fuel_Type'],
        features_dict['Seller_Type'],
        features_dict['Transmission']
    ]], columns=['Present_Price', 'Kms_Driven', 'Years_Service', 'Owner',
                 'Fuel_Type', 'Seller_Type', 'Transmission'])
    
    prediction = model.predict(input_data)[0]
    return round(prediction, 2)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form
        
        required_fields = ['Fuel_Type', 'Seller_Type', 'Transmission', 
                           'Present_Price', 'Kms_Driven', 'Year', 'Owner']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400
        
        features = {
            'Fuel_Type': data['Fuel_Type'],
            'Seller_Type': data['Seller_Type'],
            'Transmission': data['Transmission'],
            'Present_Price': float(data['Present_Price']),
            'Kms_Driven': float(data['Kms_Driven']),
            'Year': int(data['Year']),
            'Owner': int(data['Owner'])
        }
        
        predicted_price = predict_price(features)
        return jsonify({'predicted_selling_price_lakh': predicted_price})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'running', 'model_loaded': model is not None})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# Load the model
try:
    model = joblib.load('random_forest_model.joblib')
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

def prepare_features(user_input):
    """
    Convert user-friendly inputs to model features
    """
    # Initialize feature array with zeros (35 features total)
    features = np.zeros(35)
    
    # Get feature names from the model
    feature_names = model.feature_names_in_
    
    # Map user inputs to feature indices
    feature_mapping = {
        'temp': 'temp',
        'humidity': 'humidity', 
        'windspeed': 'windspeed',
        'year': ['year_0', 'year_1'],
        'season': ['season_1', 'season_2', 'season_3', 'season_4'],
        'weather': ['weather_condition_1', 'weather_condition_2', 'weather_condition_3'],
        'weekday': ['weekday_0', 'weekday_1', 'weekday_2', 'weekday_3', 'weekday_4', 'weekday_5', 'weekday_6'],
        'holiday': ['holiday_0', 'holiday_1'],
        'workingday': ['workingday_0', 'workingday_1']
    }
    
    # Set default weather values (assuming average conditions)
    # Temperature (normalized 0-1) - default to moderate temperature
    if 'temp' in feature_names:
        temp_idx = np.where(feature_names == 'temp')[0][0]
        features[temp_idx] = 0.5  # Default to moderate temperature
    
    # Humidity (normalized 0-1) - default to moderate humidity
    if 'humidity' in feature_names:
        humidity_idx = np.where(feature_names == 'humidity')[0][0]
        features[humidity_idx] = 0.6  # Default to moderate humidity
    
    # Windspeed (normalized 0-1) - default to light wind
    if 'windspeed' in feature_names:
        windspeed_idx = np.where(feature_names == 'windspeed')[0][0]
        features[windspeed_idx] = 0.2  # Default to light wind
    
    # Year encoding (one-hot)
    year = user_input['year']
    if year == 2011:
        if 'year_0' in feature_names:
            year_0_idx = np.where(feature_names == 'year_0')[0][0]
            features[year_0_idx] = 1
    elif year == 2012:
        if 'year_1' in feature_names:
            year_1_idx = np.where(feature_names == 'year_1')[0][0]
            features[year_1_idx] = 1
    
    # Season encoding (one-hot)
    season = user_input['season']
    season_mapping = {
        'spring': 'season_1',
        'summer': 'season_2', 
        'fall': 'season_3',
        'winter': 'season_4'
    }
    if season in season_mapping:
        season_feature = season_mapping[season]
        if season_feature in feature_names:
            season_idx = np.where(feature_names == season_feature)[0][0]
            features[season_idx] = 1
    
    # Weather condition encoding (one-hot)
    weather = user_input['weather']
    weather_mapping = {
        'clear': 'weather_condition_1',
        'misty': 'weather_condition_2',
        'rainy': 'weather_condition_3'
    }
    if weather in weather_mapping:
        weather_feature = weather_mapping[weather]
        if weather_feature in feature_names:
            weather_idx = np.where(feature_names == weather_feature)[0][0]
            features[weather_idx] = 1
    
    # Weekday encoding (one-hot)
    weekday = user_input['weekday']
    weekday_mapping = {
        'monday': 'weekday_0',
        'tuesday': 'weekday_1',
        'wednesday': 'weekday_2',
        'thursday': 'weekday_3',
        'friday': 'weekday_4',
        'saturday': 'weekday_5',
        'sunday': 'weekday_6'
    }
    if weekday in weekday_mapping:
        weekday_feature = weekday_mapping[weekday]
        if weekday_feature in feature_names:
            weekday_idx = np.where(feature_names == weekday_feature)[0][0]
            features[weekday_idx] = 1
    
    # Holiday encoding (one-hot)
    holiday = user_input['holiday']
    if holiday == 'no':
        holiday_feature = 'holiday_0'
    elif holiday == 'yes':
        holiday_feature = 'holiday_1'
    
    if holiday_feature in feature_names:
        holiday_idx = np.where(feature_names == holiday_feature)[0][0]
        features[holiday_idx] = 1
    
    # Working day encoding (one-hot)
    workingday = user_input['workingday']
    if workingday == 'no':
        workingday_feature = 'workingday_0'
    elif workingday == 'yes':
        workingday_feature = 'workingday_1'
    
    if workingday_feature in feature_names:
        workingday_idx = np.where(feature_names == workingday_feature)[0][0]
        features[workingday_idx] = 1
    
    # Set default values for other features (assuming typical values)
    # Month (default to current month)
    current_month = datetime.now().month
    month_feature = f'month_{current_month}'
    if month_feature in feature_names:
        month_idx = np.where(feature_names == month_feature)[0][0]
        features[month_idx] = 1
    
    return features.reshape(1, -1)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Get user input
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['weekday', 'holiday', 'workingday', 'year', 'season', 'weather']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Prepare features
        features = prepare_features(data)
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Round to nearest integer (bike count)
        prediction = int(round(prediction))
        
        return jsonify({
            'prediction': prediction,
            'message': f'Predicted bike rentals: {prediction}'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/explanation')
def explanation():
    return render_template('explanation.html')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

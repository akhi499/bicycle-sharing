# Bike Sharing Demand Predictor

A sophisticated web application that predicts bike sharing demand using machine learning. This project demonstrates the complete pipeline from data preprocessing to model deployment with a modern web interface.

## 🎯 Project Overview

This application uses a **Random Forest Regressor** trained on historical bike sharing data to predict rental demand based on weather conditions and temporal factors. The model was trained on a dataset containing bike rental information from 2011-2012, including weather data, seasonal patterns, and usage trends.

## 🏗️ Backend Architecture

### **Flask Application Structure**
```
app.py
├── Model Loading & Initialization
├── Feature Engineering Pipeline
├── API Endpoints
└── Error Handling
```

### **Core Components**

#### **1. Model Loading (`app.py:8-15`)**
```python
# Load the pre-trained Random Forest model
model = joblib.load('random_forest_model.joblib')
```
- **Model Type**: Random Forest Regressor (scikit-learn)
- **File Format**: Joblib serialization (efficient for scikit-learn objects)
- **Model Size**: 500 decision trees
- **Feature Count**: 35 total features

#### **2. Feature Engineering Pipeline (`prepare_features()` function)**

The backend transforms user-friendly inputs into the model's expected format:

**Input Processing Flow:**
```
User Input → Feature Mapping → One-Hot Encoding → Model Prediction
```

**Feature Categories:**

1. **Weather Features (Continuous)**
   - `temp`: Temperature normalized to 0-1 scale
   - `humidity`: Humidity percentage normalized to 0-1
   - `windspeed`: Wind speed normalized to 0-1

2. **Temporal Features (Categorical - One-Hot Encoded)**
   - `year_0`, `year_1`: Year encoding (2011=year_0, 2012=year_1)
   - `season_1`, `season_2`, `season_3`, `season_4`: Season encoding
   - `month_1` through `month_12`: Month encoding
   - `weekday_0` through `weekday_6`: Day of week encoding

3. **Categorical Features (One-Hot Encoded)**
   - `holiday_0`, `holiday_1`: Holiday status
   - `workingday_0`, `workingday_1`: Working day status
   - `weather_condition_1`, `weather_condition_2`, `weather_condition_3`: Weather conditions

#### **3. Feature Mapping Logic**

```python
# Temperature normalization (user input: -10 to 40°C → model: 0-1)
features[temp_idx] = user_input['temperature'] / 100

# One-hot encoding for categorical variables
if year == 2011:
    features[year_0_idx] = 1
elif year == 2012:
    features[year_1_idx] = 1
```

#### **4. Default Value Assignment**
For features not controlled by the user interface, the system assigns sensible defaults:
- **Month**: Current month (from system date)
- **Weekday**: Monday (weekday_0 = 1)
- **Working Day**: Yes (workingday_1 = 1)
- **Holiday**: No (holiday_0 = 1)

## 🤖 Machine Learning Model Details

### **Why Random Forest?**

**Advantages for this use case:**
1. **Handles Mixed Data Types**: Works well with both continuous (temperature) and categorical (season) features
2. **Feature Importance**: Provides interpretable feature importance scores
3. **Robust to Outliers**: Less sensitive to extreme weather conditions
4. **Non-linear Relationships**: Captures complex interactions between weather and temporal factors
5. **Ensemble Method**: Reduces overfitting through multiple decision trees

### **Model Configuration**
```python
RandomForestRegressor(
    n_estimators=500,      # 500 decision trees
    max_depth=None,        # Unlimited depth (potential overfitting risk)
    min_samples_split=2,   # Minimum samples to split a node
    min_samples_leaf=1,    # Minimum samples in a leaf
    bootstrap=True,        # Bootstrap sampling for each tree
    random_state=42,       # Reproducible results
    criterion='squared_error'  # Mean squared error for regression
)
```

### **Feature Importance Analysis**
Based on the model's feature importance scores:

1. **Temperature (51.5%)**: Most critical factor
   - Direct correlation with bike usage comfort
   - Optimal range: 15-25°C

2. **Year (26.4% combined)**: Temporal trend
   - 2012 shows higher adoption than 2011
   - Reflects growing popularity of bike sharing

3. **Humidity (5.9%)**: Weather comfort
   - High humidity reduces cycling comfort
   - Optimal range: 40-70%

4. **Wind Speed (3.6%)**: Safety factor
   - Strong winds discourage bike usage
   - Optimal range: 0-20 km/h

5. **Season (5.7% combined)**: Seasonal patterns
   - Summer and Spring show highest usage
   - Winter shows lowest usage

6. **Weather Condition (0.6%)**: Safety and comfort
   - Clear weather preferred
   - Rain/snow significantly reduces usage

## 🔄 Data Processing Pipeline

### **Input Validation**
```python
required_fields = ['temperature', 'humidity', 'windspeed', 'year', 'season', 'weather']
for field in required_fields:
    if field not in data:
        return jsonify({'error': f'Missing required field: {field}'}), 400
```

### **Feature Engineering Steps**
1. **Initialize Feature Vector**: Create 35-element zero array
2. **Map Continuous Features**: Normalize temperature, humidity, windspeed
3. **Apply One-Hot Encoding**: Set appropriate categorical feature to 1
4. **Set Default Values**: Assign defaults for non-user features
5. **Reshape for Model**: Convert to 2D array (1 sample, 35 features)

### **Prediction Process**
```python
# Prepare features
features = prepare_features(data)

# Make prediction
prediction = model.predict(features)[0]

# Round to nearest integer (bike count)
prediction = int(round(prediction))
```

## 🌐 API Architecture

### **RESTful Endpoints**

#### **GET /** - Main Interface
- Serves the HTML template
- No authentication required
- Returns: HTML page with interactive form

#### **POST /predict** - Prediction Endpoint
- **Input**: JSON with 6 user parameters
- **Processing**: Feature engineering + model prediction
- **Output**: JSON with prediction and message
- **Error Handling**: Comprehensive validation and error responses

#### **GET /feature_importance** - Model Information
- Returns top 7 most important features
- Useful for understanding model behavior
- No input required

### **Request/Response Examples**

**Prediction Request:**
```json
{
  "temperature": 25,
  "humidity": 60,
  "windspeed": 15,
  "year": 2012,
  "season": "summer",
  "weather": "clear"
}
```

**Prediction Response:**
```json
{
  "prediction": 4523,
  "message": "Predicted bike rentals: 4523"
}
```

**Error Response:**
```json
{
  "error": "Missing required field: temperature"
}
```

## 🎨 Frontend-Backend Integration

### **Data Flow**
```
User Input (HTML Form) 
    ↓
JavaScript Validation
    ↓
AJAX POST Request
    ↓
Flask Backend Processing
    ↓
Feature Engineering
    ↓
Model Prediction
    ↓
JSON Response
    ↓
Frontend Display with Animations
```

### **Real-time Features**
- **Input Validation**: Client-side validation before API calls
- **Loading States**: Visual feedback during prediction
- **Error Handling**: User-friendly error messages
- **Result Animation**: Smooth number counting animation
- **Analysis Text**: Contextual insights based on prediction

## 📊 Model Performance & Limitations

### **Strengths**
- **High Accuracy**: Good performance on historical data
- **Interpretable**: Feature importance provides insights
- **Robust**: Handles various weather conditions
- **Fast Inference**: Quick predictions for real-time use

### **Limitations**
- **Training Data**: Limited to 2011-2012 data
- **Geographic Scope**: Specific to the original dataset location
- **Feature Dependencies**: Assumes similar patterns in new data
- **Overfitting Risk**: Unlimited tree depth may cause overfitting

### **Prediction Range**
- **Typical Range**: 0-8,000+ bike rentals
- **Minimum Conditions**: Cold, rainy, windy winter day
- **Maximum Conditions**: Warm, clear summer day

## 🚀 Deployment Considerations

### **Production Readiness**
- **Error Handling**: Comprehensive exception handling
- **Input Validation**: Both client and server-side validation
- **Security**: Basic input sanitization
- **Performance**: Efficient feature processing

### **Scaling Options**
- **Horizontal Scaling**: Multiple Flask instances behind load balancer
- **Caching**: Redis for model caching
- **Database**: Store predictions and user interactions
- **Monitoring**: Add logging and metrics collection

## 🔧 Installation & Setup

### **Prerequisites**
- Python 3.8+
- pip package manager

### **Installation Steps**
```bash
# Clone or download the project
cd bike-sharing-predictor

# Install dependencies
pip install -r requirements.txt

# Ensure model file is present
ls random_forest_model.joblib

# Start the application
python app.py
```

### **Dependencies**
```
Flask>=2.0.0          # Web framework
joblib>=1.0.0         # Model serialization
numpy>=1.20.0         # Numerical computing
pandas>=1.3.0         # Data manipulation
scikit-learn>=1.0.0   # Machine learning
```

## 📁 Project Structure
```
├── app.py                    # Flask backend application
├── random_forest_model.joblib # Trained ML model (500 trees)
├── requirements.txt          # Python dependencies
├── README.md                # This documentation
└── templates/
    └── index.html           # Frontend HTML template
```

## 🎯 Use Cases & Applications

### **Primary Use Cases**
1. **Bike Sharing Operations**: Optimize bike distribution
2. **Urban Planning**: Understand transportation patterns
3. **Weather Impact Analysis**: Study weather effects on mobility
4. **Educational Tool**: Demonstrate ML concepts
5. **Business Intelligence**: Predict demand for bike sharing services

### **Potential Extensions**
- **Real-time Weather Integration**: Connect to weather APIs
- **Geographic Expansion**: Train on multiple city datasets
- **Time Series Features**: Add hourly/daily patterns
- **External Factors**: Include events, holidays, traffic data
- **Model Retraining**: Implement online learning capabilities

## 🔍 Technical Deep Dive

### **Feature Engineering Details**
The model expects a 35-feature vector with specific encoding:
- **Continuous Features**: Normalized to 0-1 range
- **Categorical Features**: One-hot encoded (binary)
- **Missing Features**: Filled with sensible defaults
- **Feature Order**: Must match training data exactly

### **Model Interpretability**
- **Feature Importance**: Shows which factors matter most
- **Decision Trees**: Can be visualized for individual predictions
- **Partial Dependence**: Shows effect of individual features
- **SHAP Values**: Could be added for more detailed explanations

This comprehensive backend architecture ensures reliable, scalable, and maintainable bike sharing demand predictions with a focus on user experience and model interpretability.

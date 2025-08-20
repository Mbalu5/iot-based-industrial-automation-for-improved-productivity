import pandas as pd
import numpy as np
import requests
import re
import pyttsx3
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
# Initialize text-to-speech engine
engine = pyttsx3.init()
# Load dataset
dataset = pd.read_csv(r'D:\iot\12_projects\ultrasonic\industrail_productivity_dataset.csv')
# Ensure proper mapping of categories
dataset['Category'] = dataset['Category'].map({'Safe': 0, 'Dangerous': 1})
# Check for missing values
dataset.dropna(inplace=True)
# Split data
X = dataset[['Distance_cm']]
y = dataset['Category']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
# Evaluate model
y_pred = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
# Fetch input value from API
api_url = "https://api.thingspeak.com/channels/2872413/feeds.json?results"
try:
    response = requests.get(api_url)
    response.raise_for_status()  # Raise exception for HTTP errors
    data = response.json()
    feeds = data.get("feeds", [])
    if feeds:
        raw_value = feeds[-1].get("field1")
        if raw_value is not None:
            match = re.search(r"\d+", raw_value)
            if match:
                input_distance_value = int(match.group())
                # Predict category
                prediction = model.predict([[input_distance_value]])[0]
                predicted_level = 'Safe' if prediction == 0 else 'Dangerous'
                print(f"Predicted Distance: {input_distance_value} cm - {predicted_level}")
                # Voice output based on prediction
                engine.say(predicted_level)
                engine.runAndWait()
            else:
                print("No valid distance value found in API response.")
        else:
            print("No 'field1' value found in API response.")
    else:
        print("No data available from the API.")
except requests.RequestException as e:
    print(f"Error fetching data from API: {e}")

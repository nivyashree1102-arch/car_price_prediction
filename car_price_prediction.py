
# Car Price Prediction using Machine Learning

# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

# Step 2: Load dataset
data = pd.read_csv("car data.csv")

print("Dataset Loaded Successfully!")
print(data.head())

# Step 3: Data preprocessing
data = data.drop_duplicates()

# Select input features
X = data[['Year', 'Present_Price', 'Driven_kms',
          'Fuel_Type', 'Selling_type',
          'Transmission', 'Owner']]

# Select target variable
y = data['Selling_Price']

# Step 4: Handle categorical data
categorical_features = [
    'Fuel_Type', 'Selling_type', 'Transmission'
]

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'),
         categorical_features)
    ],
    remainder='passthrough'
)

# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Create regression model
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=100, random_state=42
    ))
])

# Step 7: Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# Step 8: Predict car prices
y_pred = model.predict(X_test)

# Step 9: Model evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Step 10: Predict a car price
predicted_price = model.predict(pd.DataFrame([{
    'Year': 2018,
    'Present_Price': 5.5,
    'Driven_kms': 30000,
    'Fuel_Type': 'Petrol',
    'Selling_type': 'Dealer',
    'Transmission': 'Manual',
    'Owner': 0
}]))

print("\nPredicted Car Price:",
      round(predicted_price[0], 2), "Lakhs")

# Step 11: Display prediction chart
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Car Price Prediction")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.tight_layout()
plt.show()

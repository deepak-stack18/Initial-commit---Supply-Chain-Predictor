import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def train_delay_predictor():
    # 1. Load the scaled data
    df = pd.read_csv('supply_chain_scaled.csv')

    # 2. Define Features (X) and Target (y)
    # We drop 'Is_Anomaly' because the model shouldn't "know" it's an anomaly during training
    X = df.drop(['Delay_Hours', 'Is_Anomaly'], axis=1)
    y = df['Delay_Hours']

    # 3. Split into Training (80%) and Testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Initialize and Train the Model
    # n_estimators=100 means we are using 100 decision trees
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 5. Make Predictions and Evaluate
    predictions = model.predict(X_test)
    
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    print(f"--- Model Performance ---")
    print(f" Root Mean Squared Error (RMSE): {round(rmse, 2)} hours")
    print(f" R-Squared (R2) Score: {round(r2, 2)}")
    
    # Save the feature importance for the presentation
    importances = pd.DataFrame({'Feature': X.columns, 'Importance': model.feature_importances_})
    print("\nFeature Importance:")
    print(importances.sort_values(by='Importance', ascending=False))

if __name__ == "__main__":
    train_delay_predictor()
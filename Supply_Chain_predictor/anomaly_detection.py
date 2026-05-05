import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

def detect_bottlenecks():
    # 1. Load the scaled data
    df = pd.read_csv('supply_chain_scaled.csv')
    
    # 2. Features for Anomaly Detection
    # We use the same features, but let the model find the "weird" ones
    X = df.drop(['Delay_Hours', 'Is_Anomaly'], axis=1)

    # 3. Initialize Isolation Forest
    # contamination=0.05 means we expect roughly 5% of the data to be 'weird'
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    
    # 4. Fit and Predict
    # Returns 1 for normal, -1 for anomaly
    df['Anomaly_Score'] = iso_forest.fit_predict(X)
    
    # 5. Compare with our "Ground Truth"
    # (Just to see how well the AI found our injected anomalies)
    found_anomalies = df[df['Anomaly_Score'] == -1]
    
    print(f"--- Anomaly Detection Report ---")
    print(f" Total Shipments Analyzed: {len(df)}")
    print(f" Potential Bottlenecks Flagged: {len(found_anomalies)}")
    
    # Visualization: Plotting Distance vs Delay to see the outliers
    plt.figure(figsize=(10, 6))
    plt.scatter(df['Distance_KM'], df['Delay_Hours'], c=df['Anomaly_Score'], cmap='coolwarm', s=15)
    plt.title("Supply Chain Bottleneck Detection (Red = Flagged Anomalies)")
    plt.xlabel("Distance (Scaled)")
    plt.ylabel("Delay (Hours)")
    plt.colorbar(label="Anomaly Score (-1: Anomaly, 1: Normal)")
    plt.show()

    # Save results
    df.to_csv('final_delivery_analysis.csv', index=False)

if __name__ == "__main__":
    detect_bottlenecks()
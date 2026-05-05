import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

def perform_eda_and_scaling():
    # 1. Load the data
    df = pd.read_csv('supply_chain_data.csv')

    # 2. Correlation Analysis
    # This helps us see the linear relationships between variables
    plt.figure(figsize=(10, 8))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.show()

    # 3. Feature Scaling (The Math Part)
    # We exclude the target 'Delay_Hours' and the label 'Is_Anomaly' from scaling
    features_to_scale = ['Distance_KM', 'Load_Weight_KG', 'Driver_Exp_Years', 'Traffic_Index', 'Weather_Condition']
    
    scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[features_to_scale] = scaler.fit_transform(df[features_to_scale])

    # 4. Save the processed data
    df_scaled.to_csv('supply_chain_scaled.csv', index=False)
    print("EDA complete and data scaled.")
    print("Processed data saved as 'supply_chain_scaled.csv'.")

if __name__ == "__main__":
    perform_eda_and_scaling()
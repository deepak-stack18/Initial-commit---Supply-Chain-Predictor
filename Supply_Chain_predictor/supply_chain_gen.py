import pandas as pd
import numpy as np

def generate_supply_chain_data(n_samples=2000):
    np.random.seed(42)

    # 1. Independent Features
    distance = np.random.uniform(50, 1000, n_samples)  # km
    load_weight = np.random.uniform(500, 5000, n_samples)  # kg
    driver_exp = np.random.uniform(1, 20, n_samples)  # years
    traffic_index = np.random.uniform(1, 10, n_samples)  # 1-10 scale
    
    # Weather: 0: Clear, 1: Rain, 2: Storm
    weather = np.random.choice([0, 1, 2], size=n_samples, p=[0.6, 0.3, 0.1])

    # 2. Mathematical Target Calculation (The "Hidden Logic")
    # Base delay is a function of distance and traffic
    delay = (distance * 0.005) + (traffic_index * 0.5) 
    
    # Adding non-linear impacts
    delay += (weather * 1.5) * (load_weight / 1000) 
    delay -= (driver_exp * 0.1)
    
    # Adding Gaussian Noise to make it realistic
    noise = np.random.normal(0, 0.5, n_samples)
    delay = np.maximum(0, delay + noise) # Delay can't be negative

    # 3. Injecting "Hidden Bottlenecks" (Anomalies for Phase 4)
    # These are rows where the delay is weirdly high despite good conditions
    num_anomalies = int(n_samples * 0.03) # 3% anomalies
    anomaly_idx = np.random.choice(n_samples, num_anomalies, replace=False)
    
    # Anomalies: Low distance, clear weather, but 10-hour delay (e.g. port strike)
    for idx in anomaly_idx:
        delay[idx] += np.random.uniform(7, 12)

    # 4. Create DataFrame
    df = pd.DataFrame({
        'Distance_KM': distance,
        'Load_Weight_KG': load_weight,
        'Driver_Exp_Years': driver_exp,
        'Traffic_Index': traffic_index,
        'Weather_Condition': weather,
        'Delay_Hours': delay,
        'Is_Anomaly': 0
    })
    df.loc[anomaly_idx, 'Is_Anomaly'] = 1

    df.to_csv('supply_chain_data.csv', index=False)
    print(f" Generated {n_samples} shipment records.")
    print("Dataset saved as 'supply_chain_data.csv'.")

if __name__ == "__main__":
    generate_supply_chain_data()
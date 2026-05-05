# st.write("App started successfully 🚀")
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, IsolationForest

# --- 1. SETTINGS & HIGH-CONTRAST STYLING ---
st.set_page_config(page_title="Smart Supply Chain AI", layout="wide")

st.markdown("""
    <style>
    /* 1. Background Image */
    .stApp {
        background: url("https://images.unsplash.com/photo-1586528116311-ad8dd3c8310d?q=80&w=2070&auto=format&fit=crop");
        background-size: cover;
        background-attachment: fixed;
    }
    
    /* 2. Deep Dark Glass Container */
    /* Using a dark navy/charcoal with 85% opacity */
    .main .block-container {
        background-color: rgba(10, 20, 30, 0.85); 
        padding: 40px !important;
        border-radius: 20px;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.1); /* Subtle border for 'glass' effect */
        margin-top: 30px;
    }

    /* 3. Pure White Text for maximum visibility */
    h1, h2, h3, p, span, label {
        color: #FFFFFF !important;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.5); /* Adds depth */
    }

    /* 4. Neon Accents for that 'AI' feel */
    [data-testid="stMetricLabel"] p {
        color: #00d4ff !important; /* Cyber Blue for labels */
        font-size: 1.1rem !important;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 800 !important;
    }

    /* 5. Custom styling for the Sidebar to match */
    [data-testid="stSidebar"] {
        background-color: rgba(15, 25, 35, 0.98);
        color: white;
    }
    
    /* Ensuring sidebar labels are white */
    [data-testid="stSidebar"] label {
        color: white !important;
    }

    /* Making the divider line visible */
    hr {
        border-color: rgba(255, 255, 255, 0.2) !important;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. DATA & MODELS (Same as before) ---
@st.cache_data
def get_data():
    return pd.read_csv('supply_chain_data.csv')

df = get_data()
X = df.drop(['Delay_Hours', 'Is_Anomaly'], axis=1)
y = df['Delay_Hours']

# Simplified training for the demo
reg_model = RandomForestRegressor(n_estimators=50, random_state=42).fit(X, y)
iso_forest = IsolationForest(contamination=0.05, random_state=42).fit(X)

# --- 3. UI LAYOUT ---
st.title(" Smart Supply Chain: Transit Risk Predictor")
st.markdown("Predicting Delays & Detecting Hidden Bottlenecks using Random Forest & Isolation Forest")
st.divider()

# Sidebar inputs
st.sidebar.header("🕹️ Shipment Control")
dist = st.sidebar.slider("Distance (KM)", 50, 1000, 500)
weight = st.sidebar.slider("Load Weight (KG)", 500, 5000, 2500)
exp = st.sidebar.slider("Driver Experience (Years)", 1, 20, 10)
traffic = st.sidebar.slider("Traffic Index", 1, 10, 5)
weather = st.sidebar.selectbox("Weather Condition", ["Clear", "Rain", "Storm"])

weather_map = {"Clear": 0, "Rain": 1, "Storm": 2}
input_data = pd.DataFrame([[dist, weight, exp, traffic, weather_map[weather]]], columns=X.columns)

# Calculations
prediction = reg_model.predict(input_data)[0]
risk_score = iso_forest.predict(input_data)[0]

# Metrics Display  Using Streamlit's metric component for a sleek look
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("📦 Predi  pattern is statistically anomalous. Even if weather is clear, our **Isolation Forest** has flagged this as a 'Hidden Bottleneck' based on weight-traffic-distance correlations.")
else:
    st.success("### Logistics Plan Optimized")
    st.write("The shipment is moving within normal historical bounds. No intervention needed.")

# Visualization
st.subheader(" Historical Context (Distance vs Delay)")
st.scatter_chart(df, x="Distance_KM", y="Delay_Hours", color="Is_Anomaly")
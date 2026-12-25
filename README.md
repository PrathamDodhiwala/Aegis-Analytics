# 🛡️ Aegis Analytics — Fraud Monitoring Dashboard (demo)

---

# 📌 Overview

This is a **demo** fraud-monitoring dashboard (not a banking system). It shows:

- Detecting suspicious transactions
- Predicting fraud probability
- Monitoring transaction analytics on demo data
- Generating downloadable fraud reports
- Visualizing business intelligence insights

The application uses a Random Forest model trained on **synthetic transaction data generated in `train_model.py`** (3,000 rows, fraud label drawn randomly at 7%), so scores demonstrate the dashboard flow only — they are not evidence of real fraud-detection performance.

---

# 🚀 Features

## ✅ AI & Machine Learning
- Random Forest Fraud Detection Model
- Fraud Probability Scoring
- Risk Analysis Engine
- Feature Importance Visualization
- Fraud probability scoring for entered transactions

## ✅ Dashboard Features
- Streamlit UI
- Multi-Page Navigation
- KPI Cards
- Interactive Charts
- Analytics Dashboard
- Executive Summary Reports
- CSV Upload Support
- Download Reports
- Search & Filtering

## ✅ Business Intelligence
- Fraud Rate Monitoring
- Transaction Analytics
- Risk Segmentation
- Hourly Fraud Trends
- High-Risk Transaction Tracking

---

# 🛠 Tech Stack

- Python
- Streamlit
- Scikit-learn
- Plotly
- Pandas
- NumPy
- Joblib

---

# 📂 Project Structure

```bash
Aegis-Analytics/
│
├── ai-fraud-dashboard.py
├── train_model.py
├── fraud_model.pkl
├── scaler.pkl
├── requirements.txt
└── README.md
⚙ Installation
1️⃣ Clone Repository
git clone https://github.com/PrathamDodhiwala/Aegis-Analytics.git
cd Aegis-Analytics
2️⃣ Install Dependencies
pip install -r requirements.txt
3️⃣ Train Model
python train_model.py
4️⃣ Run Application
streamlit run ai-fraud-dashboard.py
📊 Dashboard Sections
🏠 Dashboard
KPI monitoring
Fraud distribution
Transaction tracking (demo data)
Risk analysis charts
📈 Analytics
Fraud trends
Feature importance
Transaction analytics
Fraud behavior insights
🤖 Fraud Prediction
Predict suspicious transactions
Fraud probability scoring
AI-powered analysis
📁 Reports
Executive summary
Downloadable reports
Monitoring insights
🔥 Future Improvements
Deep Learning Fraud Detection
Live Banking APIs
Authentication System
Database Integration
Cloud Deployment
Email Alerts
Real-Time Streaming
SHAP Explainability
👨‍💻 Author

Pratham Dodhiwala

Data Science portfolio demo — synthetic data

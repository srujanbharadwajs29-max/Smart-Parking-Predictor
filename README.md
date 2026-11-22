# 🚗 Smart Parking Availability & Forecast Engine

An end-to-end predictive urban intelligence platform designed to forecast parking zone occupancy, prevent traffic congestion, and recommend alternative parking spaces when target areas are congested.

### 🎥 Project Demo Video
Watch the interactive dashboard and recommendation system in action: **[Smart Parking Dashboard Demo Video (Google Drive)](https://drive.google.com/file/d/1BUC1XkJ143zZGLMILWWaSTmrWXzBgaTI/view?usp=sharing)**

---

## ⚡ Platform Architecture

### Folder Structure
```
smart_parking/
├── app/
│   ├── streamlit_app.py        # Main Dashboard entrypoint
│   └── pages/
│       ├── 1_📊_Overview.py     # KPIs & Spatial zone heatmaps
│       ├── 2_📈_Analytics.py    # Historical trend profiles
│       ├── 3_🔮_Predictor.py    # Occupancy forecaster
│       └── 4_🧭_Recommendations.py # Smart Rerouting engine
├── data/
│   ├── raw/                    # Raw Kaggle analytics CSVs
│   └── processed/              # Cleaned & Engineered datasets
├── models/                     # Serialized pipelines & metadata (.joblib)
├── src/
│   ├── data/                   # make_dataset.py cleaning pipeline
│   ├── features/               # build_features.py feature pipeline
│   ├── models/                 # train_model.py, predict_model.py, recommendation.py
│   └── utils/                  # Statistical & utility helpers
└── requirements.txt            # Production dependencies list
```

### Data & Inference Pipeline
```
 ┌─────────────────┐      ┌────────────────────────┐      ┌───────────────────────────┐
 │ Raw Usage Logs  │ ───> │ Ingestion & Cleaning  │ ───> │  Feature Engineering      │
 │ (data/raw/*.csv)│      │ (make_dataset.py)      │      │  (build_features.py)      │
 └─────────────────┘      └────────────────────────┘      └───────────────────────────┘
                                                                        │
 ┌─────────────────┐      ┌────────────────────────┐                    ▼
 │ streamlit run   │ <─── │ Serialized Models      │ <─── ┌───────────────────────────┐
 │ (streamlit_app) │      │ (models/*.joblib)      │      │ Model Training & Optuna   │
 └─────────────────┘      └────────────────────────┘      │ (train_model.py)          │
                                                          └───────────────────────────┘
```

---

## ⚙️ Installation & Setup

### 📂 Dataset Source
This project uses the following Kaggle dataset for training and evaluation:
* **Dataset Link:** [Smart Parking Usage and Occupancy Analytics](https://www.kaggle.com/datasets/jayjoshi37/smart-parking-usage-and-occupancy-analytics)
* **Setup:** Download the dataset files and place the raw CSVs into the [data/raw/](file:///c:/Users/NKIT/Desktop/smart_parking/data/raw) directory before running the pipeline.

### 1. Pre-requisites
Ensure you have Python 3.13 (or newer) installed on your system.

### 2. Install Pinned Dependencies
Install all required libraries using the pinned versions in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3. Run the Data & Model Pipeline
Prepare the datasets and train the predictive models:
```bash
# 1. Clean and prepare raw data
python src/data/make_dataset.py

# 2. Extract leakage-safe time-series features
python src/features/build_features.py

# 3. Train ML models & optimize hyperparameters (e.g. 25 Optuna trials)
python src/models/train_model.py --n-trials 25
```

---

## 🖥️ Running the Streamlit App
Start the interactive dashboard locally:
```bash
streamlit run app/streamlit_app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📈 Model Performance & Metrics

The system trains regression models to forecast the exact occupancy rate percentage, and classification models to predict the occupancy category (**Low** / **Medium** / **High**).

### 1. Regression Models Leaderboard (Target: `occupancy_rate_percent`)
* **Linear Regression:** $R^2 = 0.1925$ | $\text{RMSE} = 29.36$ | $\text{MAE} = 24.85$
* **Random Forest (Winner):** $R^2 = 0.1639$ | $\text{RMSE} = 29.87$ | $\text{MAE} = 25.23$ *(Tuned RMSE: **29.43**)*
* **CatBoost:** $R^2 = 0.1581$ | $\text{RMSE} = 29.98$ | $\text{MAE} = 24.99$
* **XGBoost:** $R^2 = 0.0953$ | $\text{RMSE} = 31.08$ | $\text{MAE} = 25.83$
* **LightGBM:** $R^2 = 0.0482$ | $\text{RMSE} = 31.88$ | $\text{MAE} = 25.94$

### 2. Classification Models Leaderboard (Target: `occupancy_class`)
* **Random Forest (Winner):** $\text{Accuracy} = 0.5383$ | $\text{Macro-F1} = 0.4233$ *(Tuned Macro-F1: **0.4292**)*
* **XGBoost:** $\text{Accuracy} = 0.5204$ | $\text{Macro-F1} = 0.4227$
* **LightGBM:** $\text{Accuracy} = 0.4872$ | $\text{Macro-F1} = 0.3926$

### 🛠️ Key Engineering Highlights
* **Time-Series Leakage Safeguard:** All lag features (`lag_1h`, `lag_2h`, etc.) and rolling statistics (`rolling_mean`, `ema`) are computed strictly per parking lot and shifted by 1 hour before window calculations are applied. This guarantees that future values never leak into training rows.
* **Zone Rerouting Alignment:** Solved a dataset layout issue by mapping unique transaction rows to their corresponding spatial parking zones (`Mall`, `Hospital`, `Office`, etc.), enabling high-fidelity group-wise temporal calculations.
* **SHAP Interpretability:** Features like `total_slots`, `lag_24h_occupancy`, and `rolling_std` represent the strongest predictors of parking demand.

* Learning GitHub Pull Requests!
* ## Future Improvements

- Real-time parking availability integration.

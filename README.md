# BCG Customer Churn Prediction

A machine learning project for predicting customer churn using customer usage and pricing data.

## Features

- **Trained Machine Learning Model**: Random Forest classifier predicting customer churn probability and labels.
- **FastAPI Backend**: High-performance REST API with in-memory model caching, feature validation, and CORS support.
- **Streamlit Frontend Dashboard**: Interactive web app with CSV upload, batch predictions, key metrics, distribution charts, and CSV download.
- **Dual Execution Modes**: Predict via the FastAPI backend or run standalone directly with the local model.
- **Automated Model Downloader**: Script to download the pre-trained model artifact from Hugging Face with integrity verification.

## Tech Stack

- **Python**: 3.10+
- **Machine Learning**: Scikit-learn, Joblib, NumPy, Pandas
- **Backend API**: FastAPI, Uvicorn, Pydantic
- **Frontend Dashboard**: Streamlit
- **Data Visualization**: Altair, Matplotlib, Seaborn

## Project Structure

```text
BCG x/
├── Data/                             # Customer and pricing CSV datasets
├── Notebook/                         # EDA, feature engineering, and modeling notebooks
├── models/
│   ├── churn_model.joblib            # Trained Random Forest model (git-ignored)
│   └── feature_columns.json          # Expected model feature names
├── app.py                            # Streamlit frontend dashboard
├── main.py                           # FastAPI prediction server
├── train_model.py                    # Model training script
├── download_model.py                 # Hugging Face model downloader
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation
└── .gitignore                        # Git ignore rules
```

## Setup & Installation

1. **Activate your Python environment**:
   ```bash
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure model artifacts are present**:
   If `models/churn_model.joblib` is not already present, download it:
   ```bash
   python download_model.py
   ```
   Or train a new model from the prepared dataset:
   ```bash
   python train_model.py
   ```

## Running the Application

### 1. Start the FastAPI Backend
```bash
uvicorn main:app --reload --port 8000
```
- API Base URL: `http://127.0.0.1:8000`
- Interactive API Docs (Swagger): `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`
- Features endpoint: `http://127.0.0.1:8000/features`

### 2. Start the Streamlit Frontend
In a separate terminal:
```bash
streamlit run app.py
```
- Open `http://localhost:8501` in your browser.
- Upload an engineered customer data CSV (e.g. from `Data/`).
- Click **Predict Churn** to view metrics, charts, and download the prediction CSV.
- Use the sidebar to switch between **FastAPI Backend** and **Direct Local Model** or test different API endpoints.

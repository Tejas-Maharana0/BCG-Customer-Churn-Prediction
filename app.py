from pathlib import Path
import json
import os
import time

import joblib
import pandas as pd
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
LOCAL_MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"
LOCAL_FEATURES_PATH = BASE_DIR / "models" / "feature_columns.json"

def _get_default_api_url() -> str:
    try:
        secret_url = st.secrets.get("API_URL")
    except Exception:
        secret_url = None
    return (
        secret_url
        or os.getenv("API_URL")
        or "http://127.0.0.1:8000"
    ).rstrip("/")


DEFAULT_API_URL = _get_default_api_url()

MAX_RETRIES = 3
RETRY_STATUS_CODES = {429, 502, 503, 504}


def api_request(method: str, url: str, **kwargs) -> requests.Response:
    """Retry temporary API failures with exponential backoff and rate-limit handling."""
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.request(method, url, **kwargs)

            if response.status_code in RETRY_STATUS_CODES and attempt < MAX_RETRIES - 1:
                if response.status_code == 429:
                    # Respect Retry-After header if given, capped at 5 seconds
                    try:
                        wait_sec = min(int(response.headers.get("Retry-After", 2)), 5)
                    except (ValueError, TypeError):
                        wait_sec = 2
                    time.sleep(wait_sec)
                else:
                    time.sleep(2**attempt)
                continue

            response.raise_for_status()
            return response

        except (requests.Timeout, requests.ConnectionError):
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(2**attempt)

    raise requests.RequestException(
        f"API request to {url} failed after {MAX_RETRIES} attempts (status: {getattr(response, 'status_code', 'unknown')})."
    )


@st.cache_resource(show_spinner=False)
def get_local_model():
    """Cache the local model in memory for standalone/fallback execution."""
    if not LOCAL_MODEL_PATH.exists():
        return None
    return joblib.load(LOCAL_MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_local_features():
    """Cache local feature names."""
    if not LOCAL_FEATURES_PATH.exists():
        return None
    with open(LOCAL_FEATURES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_direct(df: pd.DataFrame, features: list[str]) -> list[dict]:
    """Run predictions directly using the local model artifact."""
    model = get_local_model()
    if model is None:
        raise RuntimeError("Local model file not found in models/churn_model.joblib.")

    X = df[features].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([float("inf"), float("-inf")], float("nan"))

    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None

    results = []
    for idx, p in enumerate(preds):
        item = {
            "prediction": int(p),
            "churn_label": "Yes" if int(p) == 1 else "No",
        }
        if probs is not None:
            item["churn_probability"] = round(float(probs[idx]), 4)
        results.append(item)
    return results


st.set_page_config(
    page_title="Customer Churn Prediction | BCG",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Customer Churn Prediction")
st.caption("Machine Learning • Customer Analytics • Churn Risk Assessment")

st.info(
    "Upload a CSV containing the engineered features expected by the trained model. "
    "The app adds predictions to your uploaded rows; it does not modify your source file."
)

# Initialize Session State
if "results_df" not in st.session_state:
    st.session_state["results_df"] = None
if "current_file_id" not in st.session_state:
    st.session_state["current_file_id"] = None

local_model_ready = LOCAL_MODEL_PATH.exists() and LOCAL_FEATURES_PATH.exists()

# Sidebar Configuration
with st.sidebar:
    st.header("Execution Settings")

    mode_options = []
    if local_model_ready:
        mode_options.append("Direct Local Model (Recommended)")
    mode_options.append("FastAPI Backend")

    execution_mode = st.radio(
        "Prediction engine",
        options=mode_options,
        index=0,
        help="Direct Local Model runs immediately without external servers or rate limits. FastAPI Backend queries a REST service.",
    )

    if "FastAPI Backend" in execution_mode:
        st.subheader("API Connection")
        preset = st.selectbox(
            "Target server",
            options=["Local (http://127.0.0.1:8000)", "Cloud (Render)", "Custom URL"],
            index=0 if ("127.0.0.1" in DEFAULT_API_URL or "localhost" in DEFAULT_API_URL) else 1,
        )

        if preset == "Local (http://127.0.0.1:8000)":
            api_url = "http://127.0.0.1:8000"
        elif preset == "Cloud (Render)":
            api_url = "https://bcg-customer-churn-api.onrender.com"
        else:
            api_url = st.text_input("Custom backend URL", value=DEFAULT_API_URL).rstrip("/")

        st.caption(f"Active URL: `{api_url}`")

        if st.button("Check API Status", width="stretch"):
            try:
                response = api_request("GET", f"{api_url}/health", timeout=10)
                health = response.json()
                if health.get("model_available"):
                    st.success("API is online and model artifacts are ready.")
                else:
                    st.warning("API is running, but model files are missing on server.")
            except Exception as exc:
                if "429" in str(exc):
                    st.error(
                        "Remote server hit rate limits (HTTP 429 Too Many Requests). "
                        "Switch to 'Direct Local Model' above for uninterrupted predictions."
                    )
                else:
                    st.error(f"Cannot connect to API: {exc}")
    else:
        api_url = None
        st.success("Direct mode active: Predictions run locally with zero latency and no rate limits.")


uploaded_file = st.file_uploader(
    "Upload engineered customer data (CSV)",
    type=["csv"],
)

# Reset state when a different file is uploaded
if uploaded_file is not None:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state["current_file_id"] != file_id:
        st.session_state["results_df"] = None
        st.session_state["current_file_id"] = file_id

    try:
        data = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read the CSV file: {exc}")
        st.stop()

    st.subheader("Data Preview")
    st.write(f"Rows: **{len(data):,}** | Columns: **{len(data.columns):,}**")
    st.dataframe(data.head(10))

    if st.button("Predict Churn", type="primary", width="stretch"):
        if data.empty:
            st.error("The uploaded CSV contains no rows.")
            st.stop()

        results = None
        total_rows = len(data)

        # Attempt prediction via chosen mode, with automatic local failover if API fails
        if "FastAPI Backend" in execution_mode:
            try:
                features_resp = api_request("GET", f"{api_url}/features", timeout=30)
                required_features = features_resp.json()["features"]

                missing = [col for col in required_features if col not in data.columns]
                if missing:
                    st.error(
                        "This CSV is missing required model features. "
                        "Please upload the engineered dataset containing the trained model columns."
                    )
                    with st.expander("View missing feature names"):
                        st.write(missing)
                    st.stop()

                batch_size = 500
                progress_bar = st.progress(0, text="Preparing predictions via API...")
                status_text = st.empty()
                api_results = []

                for start in range(0, total_rows, batch_size):
                    end = min(start + batch_size, total_rows)
                    batch = data.iloc[start:end][required_features]
                    batch = batch.astype(object).where(pd.notna(batch), None)

                    payload = {"records": batch.to_dict(orient="records")}
                    status_text.info(f"Predicting rows {start + 1:,}–{end:,} of {total_rows:,}...")

                    prediction_response = api_request(
                        "POST",
                        f"{api_url}/predict",
                        json=payload,
                        timeout=90,
                    )
                    batch_results = prediction_response.json()["predictions"]

                    if len(batch_results) != len(batch):
                        raise ValueError(
                            f"Backend returned {len(batch_results)} predictions for {len(batch)} input rows."
                        )

                    api_results.extend(batch_results)
                    progress_bar.progress(
                        min(end / total_rows, 1.0),
                        text=f"Processed {end:,} of {total_rows:,} rows",
                    )

                status_text.success(f"Generated predictions for {len(api_results):,} rows via API.")
                results = api_results

            except requests.RequestException as exc:
                if local_model_ready:
                    st.warning(
                        f"⚠️ Backend API at `{api_url}` failed ({exc}). "
                        "Automatically falling back to Direct Local Model so your predictions complete..."
                    )
                    required_features = get_local_features()
                    missing = [col for col in required_features if col not in data.columns]
                    if missing:
                        st.error("This CSV is missing required model features.")
                        with st.expander("View missing feature names"):
                            st.write(missing)
                        st.stop()
                    with st.spinner("Calculating predictions locally..."):
                        results = predict_direct(data, required_features)
                    st.success(f"Successfully generated predictions for {len(results):,} rows using local model.")
                else:
                    st.error(
                        f"Could not get predictions from backend ({exc}). "
                        "Ensure the local FastAPI server is running (`uvicorn main:app --reload`)."
                    )
                    st.stop()
            except (KeyError, ValueError, RuntimeError) as exc:
                st.error(f"Prediction error: {exc}")
                st.stop()
        else:
            # Direct Local Model
            try:
                required_features = get_local_features()
                if not required_features:
                    st.error("Could not load local feature list from models/feature_columns.json.")
                    st.stop()

                missing = [col for col in required_features if col not in data.columns]
                if missing:
                    st.error("This CSV is missing required model features.")
                    with st.expander("View missing feature names"):
                        st.write(missing)
                    st.stop()

                with st.spinner("Calculating predictions locally..."):
                    results = predict_direct(data, required_features)
                st.success(f"Generated predictions for {len(results):,} rows locally.")

            except Exception as exc:
                st.error(f"Prediction error: {exc}")
                st.stop()

        if results:
            result_df = data.copy()
            result_df["Predicted_Churn"] = [res["churn_label"] for res in results]
            result_df["Churn_Probability"] = [res.get("churn_probability") for res in results]
            st.session_state["results_df"] = result_df


# Display Prediction Results from Session State
if st.session_state.get("results_df") is not None:
    result_df = st.session_state["results_df"]

    st.divider()
    st.subheader("Prediction Results")

    total = len(result_df)
    churn_count = int((result_df["Predicted_Churn"] == "Yes").sum())
    no_churn_count = total - churn_count
    churn_rate = (churn_count / total * 100) if total > 0 else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers Analyzed", f"{total:,}")
    col2.metric("Predicted Churn", f"{churn_count:,}")
    col3.metric("Predicted Retained", f"{no_churn_count:,}")
    col4.metric("Churn Rate", f"{churn_rate:.1f}%")

    # Visual breakdown
    summary_df = pd.DataFrame(
        {
            "Status": ["Retained", "Churn"],
            "Customers": [no_churn_count, churn_count],
        }
    ).set_index("Status")
    st.bar_chart(summary_df)

    st.dataframe(result_df)

    csv_data = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Predictions CSV",
        data=csv_data,
        file_name="customer_churn_predictions.csv",
        mime="text/csv",
        width="stretch",
    )

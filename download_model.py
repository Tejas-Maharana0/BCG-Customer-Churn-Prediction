from pathlib import Path
import joblib
import requests

MODEL_URL = "https://huggingface.co/tejas-maharana-ai/bcg-customer-churn-model/resolve/main/churn_model.joblib"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "churn_model.joblib"


def download_model(url: str = MODEL_URL, destination: Path = MODEL_PATH):
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and destination.stat().st_size > 0:
        try:
            joblib.load(destination)
            print(f"Model already exists and is valid: {destination}")
            print(f"Model size: {destination.stat().st_size / (1024 * 1024):.2f} MB")
            return
        except Exception as exc:
            print(f"Existing model file is corrupted ({exc}). Re-downloading...")

    print("Downloading trained model from Hugging Face...")
    temp_path = destination.with_suffix(".tmp")

    try:
        with requests.get(url, stream=True, timeout=(30, 600)) as response:
            response.raise_for_status()

            with open(temp_path, "wb") as model_file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        model_file.write(chunk)

        print("Verifying downloaded model integrity...")
        joblib.load(temp_path)
        temp_path.replace(destination)

        print(f"Model downloaded and verified successfully: {destination}")
        print(f"Model size: {destination.stat().st_size / (1024 * 1024):.2f} MB")

    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download model: {exc}") from exc


def main():
    download_model()


if __name__ == "__main__":
    main()

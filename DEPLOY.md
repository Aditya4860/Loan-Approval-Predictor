# Deploying for free

The Streamlit app is live at https://loan-approval-predictor-8p7kwsfdj5l8wbymj9y3nx.streamlit.app/, deployed from `main` with Option 1 below. The API is not hosted. These are the steps to deploy it yourself. The trained model is committed, so neither option trains anything at deploy time.

## Option 1: Streamlit Community Cloud (recommended for the app)

Streamlit Community Cloud runs the Streamlit app directly from a public GitHub repository, for free.

### Files the platform uses (already in the repository)

| File | Purpose |
|---|---|
| `requirements.txt` | `-e .[app]`: installs this package and Streamlit. It is an editable install, so the app finds `models/`, `reports/` and `data/` in the repository folder. |
| `packages.txt` | `libgomp1`: the OpenMP runtime that LightGBM needs on Debian. |
| `.streamlit/config.toml` | Headless server, no usage statistics. |
| `app/streamlit_app.py` | The entry point. |
| `models/loan_model.joblib` | The trained model, loaded at start-up. |

### Steps

1. Push the repository to GitHub and make it public. To deploy before merging, use the branch `upgrade/portfolio-ml`.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Fill in:
   - **Repository:** `<your-user>/Loan-Approval-Predictor`
   - **Branch:** `main` (or `upgrade/portfolio-ml`)
   - **Main file path:** `app/streamlit_app.py`
5. Open **Advanced settings** and choose **Python 3.12**. No secrets are needed.
6. Click **Deploy**. The first build installs scikit-learn, LightGBM and SHAP, so it takes a few minutes. The first prediction after a cold start is slower while the model and the SHAP explainer load. After that the model is cached.
7. Copy the app URL into the README and your resume.

### If something goes wrong

- **`OSError: libgomp.so.1`**: `packages.txt` is missing or not in the repository root.
- **`No trained model at .../models/loan_model.joblib`**: the model file was not pushed. Check that `models/loan_model.joblib` is committed (`.gitignore` excludes every other `.joblib` file).
- **The app sleeps:** free apps sleep after a period without visitors. Opening the URL wakes it up.

## Option 2: Hugging Face Spaces with Docker (for the API)

A Docker Space runs the repository's `Dockerfile`. The image's default command starts the FastAPI service on port 8000.

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space), choose **Docker** → **Blank**, and make it public.
2. Push this repository to the Space's git remote.
3. At the top of the Space's `README.md`, add this front matter. The Space reads it; GitHub ignores it.

   ```yaml
   ---
   title: Loan Approval Predictor API
   sdk: docker
   app_port: 8000
   ---
   ```

4. The Space builds the image and serves the API. Interactive docs are at `/docs`, and `/health` reports whether the model loaded.

To serve the Streamlit app from a Space instead, set `app_port: 8501` and change the Dockerfile's last line to `CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]`.

Spaces may run the container as user id 1000 rather than the image's `appuser`. The image keeps its files world-readable and writes caches to `/tmp`, so this works either way.

## Running the containers anywhere else

```bash
docker compose up --build   # API on :8000, Streamlit on :8501
```

Both services use the same image. The app does not call the API; both import the same `loan_predictor.predict` module, so either can run alone.

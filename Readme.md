
# Enterprise Intelligence Hub — Machine Learning Applications

A compact collection of production-oriented demo applications and supporting assets for enterprise AI workflows. This repository contains Streamlit apps, training notebooks, datasets, and model artifacts for two demonstrator projects: a financial fraud risk detector and a job-market demand forecaster.

## Key Features

- **Interactive Streamlit apps** for real-time inference and model exploration:
	- `Apps/fraud_app.py` — Financial Fraud Guard (classification)
	- `Apps/job_market_app.py` — Job Market Insights (regression)
- **Training notebooks** with preprocessing and modeling experiments (PyCaret):
	- `ML training notebooks/Financial_Fraud_Guard.ipynb`
	- `ML training notebooks/job_market_insights.ipynb`
- **Datasets** used for prototyping and evaluation: `datasets/`
- **Model artifacts** expected under `Models/` (see Notes)

## Repository Structure

- `Apps/` — Streamlit applications for demonstration and lightweight UIs
- `datasets/` — CSV data used by notebooks and experiments
- `ML training notebooks/` — Jupyter notebooks used to build models
- `Models/` — Pickled model pipelines (PyCaret `load_model` format)
- `requirements.txt` — Minimal Python dependencies to run the apps

## Quick Setup

Prerequisites:

- Python 3.8+ (recommended)
- Create and activate a virtual environment

Install dependencies:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

Using conda (recommended for PyCaret)

If you prefer or require `conda` (the project was tested with Python 3.10), follow these steps. PyCaret has many compiled dependencies that are more reliably installed via `conda` / `conda-forge`.

```bash
# Create a new conda environment with Python 3.10
conda create -n eih-ml python=3.10 -y
conda activate eih-ml

# Optional: install mamba for faster installs (recommended)
conda install -n base -c conda-forge mamba -y

# Install PyCaret and its core dependencies from conda-forge
conda install -c conda-forge pycaret -y

# Finally install the remaining project requirements (if any)
pip install -r requirements.txt
```

Notes on conda usage:

- Use Python 3.10 inside the conda env — PyCaret's full feature set has best compatibility with 3.8–3.10.
- Installing `pycaret` from `conda-forge` avoids many binary build issues that occur when installing `pycaret[full]` via `pip` on newer Python versions.
- If you run into conflicts, try creating the environment and installing `pycaret` in one step: `mamba create -n eih-ml -c conda-forge pycaret python=3.10 -y`.

Notes:

- The apps expect the model artifacts to exist as PyCaret pickled pipelines named `Models/fraud_pipeline.pkl` and `Models/job_insights_pipeline.pkl`. If you trained new models in the notebooks, export them to `Models/` with these names or adjust the `MODEL_PATH` variables inside the apps.
- If you run Streamlit from a different working directory, the apps attempt a relative-path fallback (`../Models/`) — running from the repository root is simplest.

## Running the demo apps

From the repository root run either app with Streamlit:

```bash
streamlit run Apps/fraud_app.py
streamlit run Apps/job_market_app.py
```

Usage tips:

- `Apps/fraud_app.py` provides an input form for transaction metadata and returns a classification (fraud / not fraud) with a confidence indicator.
- `Apps/job_market_app.py` accepts job posting parameters and returns a forecasted application count and simple market-tier guidance.

## Data & Notebooks

- `datasets/banking_transactions.csv` — sample transactions used by the fraud notebook.
- `datasets/LinkedIn_RDB_three.csv` — job market and posting signals used by the job market notebook.
- Notebooks in `ML training notebooks/` contain the full training, feature engineering, and PyCaret pipeline export steps. Use them to reproduce or retrain models.

## Contributing

Contributions, issues, and feature requests are welcome. Suggested workflow:

1. Fork the repository and create a branch for your change.
2. Make changes and include tests or a short demo notebook when appropriate.
3. Open a pull request describing your changes and the motivation.

## License

This repository is provided for educational and demonstration purposes. Unless otherwise specified, use under the permissive MIT-style terms.

## Contact

If you have questions or want help reproducing experiments, open an issue or contact the maintainer.

## 🎓 Learn More
If you'd like more hands-on AI and Data Science tutorials, walkthroughs, and project videos, subscribe to my YouTube channel:

👉 [CODE WITH BHUTTAG](https://www.youtube.com/@CODEWITHBHUTTAG)


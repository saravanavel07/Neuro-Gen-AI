# neuro.gen — Neuro-Symbolic Intelligence Platform

**neuro.gen** is a Python-only Neuro-Symbolic AI research and decision-intelligence platform built with **Streamlit**, **PyTorch**, **Scikit-learn**, **SymPy**, **NetworkX**, **Plotly**, **SQLite**, and **FastAPI**.

It integrates statistical pattern learning from tabular neural networks with deterministic IF-THEN symbolic reasoning, interactive knowledge graphs, configurable conflict-resolution policies, and transparent decision audit trails.

---

## Architecture Overview

```
Input Data
    │
    ▼
Preprocessing (Imputation · Scaling · Encoding)
    │
    ▼
Neural Prediction (PyTorch TabularMLP / Scikit-learn Classifiers)
    │
    ▼
Symbolic Rule Evaluation (Forward Chaining · AND/OR · SymPy · Priorities)
    │
    ▼
Conflict Resolution (confidence_weighted · symbolic_override · neural_primary · consensus_strict)
    │
    ▼
Hybrid Decision + Explainable Audit Trail (SQLite)
```

---

## Project Structure

```text
neuro.gen/
├── app.py                        # Main Streamlit 12-page application
├── config/
│   ├── settings.py               # Environment settings & path confinement
│   └── theme.py                  # Dark scientific green/black/white CSS system
├── core/
│   ├── neural_engine.py          # PyTorch TabularMLP & Scikit-learn training/inference
│   ├── symbolic_engine.py        # Safe IF-THEN forward-chaining engine + SymPy
│   ├── rule_manager.py           # Persistent rule CRUD & validation
│   ├── decision_engine.py        # Neuro-symbolic conflict resolution policies
│   └── hybrid_engine.py          # Unified neuro-symbolic pipeline & benchmarking
├── modules/                      # 12 complete Streamlit pages
├── database/
│   ├── db.py                     # Parameterized SQLite manager (10 tables)
│   └── models.py                 # Typed data models
├── visualizations/
│   ├── dna_animation.py          # Animated DNA double-helix SVG/CSS logo
│   ├── particle_system.py        # Lightweight continuous micro-particle field
│   ├── neural_visualization.py   # Live neural-symbolic topology & Plotly charts
│   └── graph_visualization.py    # Interactive NetworkX + Plotly Knowledge Graph
├── api/
│   ├── main.py                   # FastAPI application entrypoint
│   ├── routes.py                 # Validated /api/v1/* endpoints
│   └── authentication.py         # secrets-based API keys & HMAC verification
├── assets/
│   ├── logo.svg
│   └── favicon.svg
├── datasets/
│   └── sample_data.csv           # 240-row behavioral risk benchmark dataset
├── saved_models/                 # Persisted .joblib neural model bundles
├── tests/
│   ├── test_neural.py
│   ├── test_symbolic.py
│   └── test_hybrid.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## Windows Installation & Launch Instructions

Open **PowerShell** or **Command Prompt** inside the `neuro.gen` project root:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### Optional: Launch the Local FastAPI Server

In a second terminal with `.venv` activated:

```bat
.venv\Scripts\activate
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation is then available at `http://127.0.0.1:8000/docs`. Generate API keys securely from the **API Playground** page in the Streamlit interface.

---

## Linux / macOS Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Running Automated Tests

```bash
pytest -v
```

Or using Python's built-in test runner:

```bash
python -m unittest discover -s tests -v
```

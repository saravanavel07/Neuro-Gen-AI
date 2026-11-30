# neuro.gen — Neuro-Symbolic Intelligence Platform

**neuro.gen** is a neuro-symbolic AI research and decision-intelligence workspace that combines neural pattern learning with deterministic symbolic reasoning. The project includes a Python intelligence engine and an animated React/TypeScript interface for exploring models, rules, datasets, experiments, knowledge graphs, and explainable decisions.

## Highlights

- Train and evaluate tabular neural models and scikit-learn classifiers.
- Define prioritized IF–THEN rules, evaluate conditions, and trace multi-step reasoning.
- Combine neural predictions and symbolic conclusions with configurable decision policies.
- Explore datasets, experiments, model metrics, predictions, and decision explanations.
- Inspect an interactive knowledge graph and neural-symbolic topology.
- Use the API playground and Python API service for local integration.
- Explore the live technology showcase: 48 tiny drifting particles, softly floating original brand-logo images, ambient logo glows, and animated cards.
- Responsive medium-to-large technology logos, with reduced-motion support for accessibility.

## Technology Stack

| Area | Technologies |
| --- | --- |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS, Motion |
| Core and data science | Python, PyTorch, scikit-learn, SymPy, NetworkX, Plotly |
| Application and API | Streamlit, FastAPI, Uvicorn |
| Persistence | SQLite |
| AI integration | Google Gemini API (`@google/genai`) |
| Visual design | CSS animations, Simple Icons brand-logo SVGs, responsive layouts |

The showcase uses original brand-mark SVG images from the Simple Icons CDN. Internet access is needed to load these logo images. The particle effects and CSS animations are rendered locally in the browser. The repository's application components remain usable if the external icon CDN is unavailable.

## Architecture

```text
React + TypeScript workspace (Vite)
              │ REST / local bridge
              ▼
Python application and API (Streamlit / FastAPI)
              │
       ┌──────┴────────┐
       ▼               ▼
 Neural engine    Symbolic engine
 PyTorch /        IF–THEN rules /
 scikit-learn     SymPy reasoning
       └──────┬────────┘
              ▼
 Hybrid decision policies → SQLite audit trail
```

The frontend is served by the TypeScript server during development. Python engine modules provide the data-science, symbolic-reasoning, and API functionality. See the source directories for implementation details.

## Repository Layout

```text
.
├── api/                 # FastAPI entrypoint, routes, and authentication
├── assets/              # Project logo and favicon
├── config/              # Python settings and theme
├── core/                # Neural, symbolic, and hybrid engines
├── database/            # SQLite manager and data models
├── datasets/            # Sample dataset
├── modules/             # Streamlit workspace pages
├── src/
│   ├── App.tsx           # React workspace and navigation
│   ├── components/       # Visualizations, pages, and animated tech showcase
│   └── index.css         # Theme and animation styles
├── tests/                # Python tests
├── visualizations/       # Python chart and particle visualizations
├── app.py                # Streamlit application entrypoint
├── package.json          # Frontend dependencies and scripts
├── requirements.txt      # Python dependencies
└── README.md
```

## Prerequisites

- Python 3.10 or later
- Node.js 20 or later and npm
- Git

## Setup

Clone the repository and install both Python and JavaScript dependencies.

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
npm install
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
npm install
```

## Run the application

Start the frontend development server from the repository root:

```bash
npm run dev
```

To run the Streamlit application in a separate terminal with the virtual environment activated:

```bash
streamlit run app.py
```

To start the FastAPI service separately:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The API's interactive documentation is available at `http://127.0.0.1:8000/docs` when the service is running. Configure any required secrets using the project's environment configuration; do not commit credentials.

## Build and checks

Build the frontend bundle:

```bash
npm run build
```

Run the TypeScript check:

```bash
npm run lint
```

Run Python tests:

```bash
pytest -v
```

## Motion and accessibility

The technology logos float gently and glow, the cards animate into view and respond to hover, and the particle field drifts continuously behind the showcase. These effects are decorative. Technology logos include accessible names, the showcase adapts to narrow screens, and animations are reduced when `prefers-reduced-motion` is enabled. External logo images are provided by Simple Icons; particle animations do not depend on that CDN.

## License

See the repository's license information for terms of use.

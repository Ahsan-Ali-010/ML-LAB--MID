# ML Lab Final — Six Algorithms

A simple full-stack Machine Learning web application built with **FastAPI** (backend)
and **HTML/JS** (frontend), implementing all six algorithms required by the lab exam:

| # | Algorithm | Type | Dataset / Environment |
|---|-----------|------|------------------------|
| 1 | Decision Tree Classifier | Supervised classification | Iris |
| 2 | Naive Bayes Classifier (GaussianNB) | Supervised classification | Iris |
| 3 | K-Nearest Neighbors (KNN) | Supervised classification | Iris |
| 4 | Support Vector Machine (SVM) | Supervised classification | Iris |
| 5 | K-Means Clustering | Unsupervised clustering | Iris |
| 6 | Reinforcement Learning (Q-learning) | Tabular RL | 4×4 Grid-World game |

---

## Repository Structure

```text
ML-LAB--MID/
├── models/              # Generated model files (.joblib) — created by train.py
│   ├── decision_tree.joblib
│   ├── naive_bayes.joblib
│   ├── knn.joblib
│   ├── svm.joblib
│   ├── kmeans.joblib
│   ├── rl_agent.joblib          # Q-table
│   └── iris_target_names.joblib
├── index.html           # Frontend: pick an algorithm, enter inputs, see output
├── main.py              # FastAPI server (CORS + all endpoints)
├── schemas.py           # Pydantic v2 request schemas
├── rl_env.py            # The 4×4 Grid-World environment (dependency-free)
├── train.py            # Trains & saves all six models
├── requirements.txt     # Python dependencies
└── README.md
```

---

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train all models (creates the models/ folder)
python train.py

# 3. Start the API (on port 8010)
uvicorn main:app --reload --port 8010
```

> If you see `WinError 10013 ... socket ... forbidden`, the port is already in
> use or reserved by Windows. Just pick another free port, e.g. `--port 8020`.
> The frontend auto-detects the port when opened via `/app`, so nothing else
> needs changing.

Then open the frontend. Either:

- Visit `http://127.0.0.1:8010/app` (recommended — the API also serves the page), **or**
- Open `index.html` directly in a browser.

Interactive API docs: `http://127.0.0.1:8010/docs`

> **Note:** `train.py` must be run before the server — the `.joblib` model files
> are git-ignored and not committed, so they are regenerated locally.

---

## API Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/` | Status + list of loaded models |
| `POST` | `/classify/{algorithm}` | `algorithm` ∈ `decision_tree`, `naive_bayes`, `knn`, `svm` |
| `POST` | `/cluster` | K-Means cluster assignment |
| `POST` | `/rl/step` | Best action for a single Grid-World cell |
| `POST` | `/rl/solve` | Full greedy path from a start cell to the goal |
| `GET`  | `/rl/grid` | Grid-World layout (used by the frontend) |
| `GET`  | `/app` | Serves `index.html` |

### Example requests

```bash
# Classification (Decision Tree / Naive Bayes / KNN / SVM)
curl -X POST http://127.0.0.1:8000/classify/knn \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'

# Clustering
curl -X POST http://127.0.0.1:8000/cluster \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":6.3,"sepal_width":3.3,"petal_length":6.0,"petal_width":2.5}'

# Reinforcement learning — solve the grid from the top-left cell
curl -X POST http://127.0.0.1:8000/rl/solve \
  -H "Content-Type: application/json" \
  -d '{"start_state":0}'
```

---

## The Reinforcement Learning game

A tabular **Q-learning** agent learns to cross a 4×4 Grid-World from the
start cell (top-left) to the goal (bottom-right) while avoiding holes:

```text
S  .  .  .          Start = cell 0
.  H  .  H          Goal  = cell 15
.  .  .  H          Holes = cells 5, 7, 11, 12
H  .  .  G
```

Rewards: reaching the goal `+10`, falling in a hole `-10`, each step `-1`.
After training, the learned policy reaches the goal, e.g. `0 → 4 → 8 → 9 → 10 → 14 → 15`.

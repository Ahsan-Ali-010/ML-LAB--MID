# main.py
# -----------------------------------------------------------------------------
# The BACKEND. This is the FastAPI web server. It:
#   1. Loads the trained models once when it starts up.
#   2. Exposes "endpoints" (URLs) the frontend can call to get predictions.
#
# Start it with:   uvicorn main:app --reload
#
# Endpoints:
#   GET  /                      -> status + which models are loaded
#   POST /classify/{algorithm}  -> Decision Tree / Naive Bayes / KNN / SVM
#   POST /cluster               -> K-Means cluster assignment
#   POST /rl/step               -> best single move for one Grid-World cell
#   POST /rl/solve              -> full path from a start cell to the goal
#   GET  /rl/grid               -> the grid layout (frontend draws it)
#   GET  /app                   -> serves the index.html page
# -----------------------------------------------------------------------------

import os
from contextlib import asynccontextmanager

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import rl_env
from schemas import ClassifierName, IrisFeatures, RLSolveRequest, RLStepRequest
from train import greedy_path   # reuse the same "follow best actions" helper

MODELS_DIR = "models"


# 'lifespan' runs code when the server starts (and could clean up on shutdown).
# We use it to load all models into memory ONCE, instead of on every request.
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()   # runs on startup
    yield           # server runs while "paused" here


app = FastAPI(
    title="ML Lab Final — Six Algorithms API", version="1.0.0", lifespan=lifespan
)

# CORS lets the HTML page (opened from a file / different port) call this API.
# allow_origins=["*"] = allow any website to call it (fine for a local lab demo).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global storage for the loaded models (filled in by load_models()).
# ---------------------------------------------------------------------------
models: dict[str, object] = {}
target_names: list[str] = ["setosa", "versicolor", "virginica"]
q_table: "np.ndarray | None" = None   # the trained RL Q-table


def _load(filename: str):
    """Load one .joblib file from the models/ folder."""
    return joblib.load(os.path.join(MODELS_DIR, filename))


def load_models() -> None:
    """Read every saved model file into memory when the server boots."""
    global models, target_names, q_table
    try:
        models = {
            "decision_tree": _load("decision_tree.joblib"),
            "naive_bayes": _load("naive_bayes.joblib"),
            "knn": _load("knn.joblib"),
            "svm": _load("svm.joblib"),
            "kmeans": _load("kmeans.joblib"),
        }
        target_names = list(_load("iris_target_names.joblib"))
        q_table = _load("rl_agent.joblib")
        print("All models loaded successfully.")
    except FileNotFoundError as exc:
        # Friendly reminder instead of a crash if train.py wasn't run yet.
        print(f"[WARN] Could not load a model: {exc}. Run `python train.py` first.")


def _require(name: str):
    """Fetch a model, or return a clear 503 error if it isn't loaded."""
    model = models.get(name)
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{name}' is not loaded. Run `python train.py` first.",
        )
    return model


# ---------------------------------------------------------------------------
# Status endpoint — handy to check the server is alive.
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "status": "ok",
        "algorithms": [
            "decision_tree",
            "naive_bayes",
            "knn",
            "svm",
            "kmeans",
            "reinforcement_learning",
        ],
        "models_loaded": sorted(models.keys())
        + (["rl_agent"] if q_table is not None else []),
    }


# ---------------------------------------------------------------------------
# ALGORITHMS 1-4: classification. One endpoint handles all four — the
# {algorithm} part of the URL decides which model to use.
# ---------------------------------------------------------------------------
@app.post("/classify/{algorithm}")
def classify(algorithm: ClassifierName, data: IrisFeatures):
    model = _require(algorithm)
    X = np.array([data.as_row()])   # shape (1, 4): one flower, four features

    pred_idx = int(model.predict(X)[0])   # model returns 0, 1, or 2
    species = target_names[pred_idx]      # turn that number into a species name

    result = {"algorithm": algorithm, "predicted_species": species}

    # Some models can also give probabilities (confidence). SVM here cannot,
    # so we only add this block when the model supports it.
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        result["probabilities"] = {
            target_names[i]: round(float(p), 4) for i, p in enumerate(proba)
        }
        result["confidence"] = round(float(np.max(proba)), 4)

    return result


# ---------------------------------------------------------------------------
# ALGORITHM 5: clustering. Returns which of the 3 clusters the flower falls in.
# ---------------------------------------------------------------------------
@app.post("/cluster")
def cluster(data: IrisFeatures):
    model = _require("kmeans")
    X = np.array([data.as_row()])
    cluster_id = int(model.predict(X)[0])
    return {
        "algorithm": "kmeans",
        "cluster": cluster_id,
        "n_clusters": int(model.named_steps["model"].n_clusters),
    }


# ---------------------------------------------------------------------------
# ALGORITHM 6: reinforcement learning (the Grid-World game).
# ---------------------------------------------------------------------------
@app.get("/rl/grid")
def rl_grid():
    """Send the grid layout so the frontend can draw the board."""
    return {
        "grid_size": rl_env.GRID_SIZE,
        "start": rl_env.START_STATE,
        "goal": rl_env.GOAL_STATE,
        "holes": sorted(rl_env.HOLES),
        "action_names": rl_env.ACTION_NAMES,
    }


@app.post("/rl/step")
def rl_step(req: RLStepRequest):
    """Given one cell, return the single best move the trained agent would make."""
    if q_table is None:
        raise HTTPException(503, "RL agent not loaded. Run `python train.py` first.")
    if rl_env.is_terminal(req.state):
        return {"state": req.state, "terminal": True, "best_action": None}
    action = int(np.argmax(q_table[req.state]))   # best action = highest Q-value
    return {
        "state": req.state,
        "terminal": False,
        "best_action": action,
        "best_action_name": rl_env.ACTION_NAMES[action],
    }


@app.post("/rl/solve")
def rl_solve(req: RLSolveRequest):
    """Follow the best move repeatedly to show the full path to the goal."""
    if q_table is None:
        raise HTTPException(503, "RL agent not loaded. Run `python train.py` first.")
    states, actions = greedy_path(q_table, req.start_state)
    return {
        "start_state": req.start_state,
        "path": states,                                   # cells visited
        "actions": [rl_env.ACTION_NAMES[a] for a in actions],  # moves taken
        "steps": len(actions),
        "reached_goal": states[-1] == rl_env.GOAL_STATE,
    }


# ---------------------------------------------------------------------------
# Convenience: serve the frontend at /app so you can open it from the server.
# ---------------------------------------------------------------------------
@app.get("/app")
def serve_frontend():
    index = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(index):
        return FileResponse(index)
    raise HTTPException(404, "index.html not found")

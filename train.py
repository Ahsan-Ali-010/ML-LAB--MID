# train.py
# -----------------------------------------------------------------------------
# This script TRAINS all six models and SAVES them to the models/ folder as
# .joblib files. Run it ONCE before starting the server:  python train.py
#
# Why save models? So the API doesn't re-train on every request — it just
# loads the already-trained model from disk (fast) and makes predictions.
#
# What gets produced in models/:
#     decision_tree.joblib   - Decision Tree Classifier   (Iris)
#     naive_bayes.joblib     - Gaussian Naive Bayes        (Iris)
#     knn.joblib             - K-Nearest Neighbors         (Iris)
#     svm.joblib             - Support Vector Machine      (Iris)
#     kmeans.joblib          - K-Means Clustering          (Iris)
#     rl_agent.joblib        - Q-learning Q-table          (Grid-World game)
# -----------------------------------------------------------------------------

import os

import joblib                       # saves/loads Python objects (our models) to disk
import numpy as np
from sklearn.datasets import load_iris          # the famous 150-flower dataset
from sklearn.cluster import KMeans              # algorithm 5: clustering
from sklearn.metrics import accuracy_score, adjusted_rand_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB            # algorithm 2
from sklearn.neighbors import KNeighborsClassifier    # algorithm 3
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler      # puts features on same scale
from sklearn.svm import SVC                           # algorithm 4
from sklearn.tree import DecisionTreeClassifier       # algorithm 1

import rl_env   # our custom Grid-World game (for algorithm 6)

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)   # create models/ folder if missing


def save(obj, filename: str) -> None:
    """Helper: write any trained object to models/<filename>."""
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(obj, path)
    print(f"   saved -> {path}")


# ---------------------------------------------------------------------------
# ALGORITHMS 1-4: the four supervised classifiers (all on the Iris dataset)
# ---------------------------------------------------------------------------
def train_classifiers() -> None:
    print("=== Training supervised classifiers (Iris) ===")

    iris = load_iris()
    X, y = iris.data, iris.target   # X = 4 measurements, y = species (0,1,2)

    # Split data: 80% to learn from (train), 20% to test accuracy on.
    # stratify=y keeps the 3 species balanced in both halves.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # All four algorithms, trained the same way so we can compare them fairly.
    classifiers = {
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "naive_bayes": GaussianNB(),
        "knn": KNeighborsClassifier(n_neighbors=5),   # looks at 5 nearest flowers
        "svm": SVC(kernel="rbf", random_state=42),
    }

    for name, model in classifiers.items():
        # A Pipeline chains steps: first scale the features, then run the model.
        # Saving the scaler INSIDE the model means new inputs get scaled the
        # exact same way automatically at prediction time.
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        pipe.fit(X_tr, y_tr)                              # <-- the learning step
        acc = accuracy_score(y_te, pipe.predict(X_te))    # how good on unseen data
        print(f" -> {name:<13} accuracy: {acc:.4f}")
        save(pipe, f"{name}.joblib")

    # Also save the readable species names ["setosa","versicolor","virginica"]
    # so the API can turn a predicted number (0/1/2) back into a name.
    save(list(iris.target_names), "iris_target_names.joblib")
    print()


# ---------------------------------------------------------------------------
# ALGORITHM 5: K-Means clustering (UNSUPERVISED - it never sees the labels)
# ---------------------------------------------------------------------------
def train_kmeans() -> None:
    print("=== Training K-Means clustering (Iris) ===")

    iris = load_iris()
    X, y = iris.data, iris.target   # we keep y ONLY to score how good clusters are

    # Ask K-Means to find 3 natural groups in the data (we don't tell it species).
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", KMeans(n_clusters=3, n_init=10, random_state=42)),
        ]
    )
    pipe.fit(X)   # note: no y here -> unsupervised

    # Adjusted Rand Index: 1.0 = clusters perfectly match the real species.
    ari = adjusted_rand_score(y, pipe.named_steps["model"].labels_)
    print(f" -> KMeans adjusted Rand index vs true species: {ari:.4f}")
    save(pipe, "kmeans.joblib")
    print()


# ---------------------------------------------------------------------------
# ALGORITHM 6: Reinforcement Learning with Q-learning on the Grid-World game
# ---------------------------------------------------------------------------
# Idea: the agent plays the game thousands of times. Each move updates a
# "Q-table" that stores how good each (cell, action) pair is. Over time the
# agent learns the best path from Start to Goal while avoiding holes.
def train_rl(
    episodes: int = 5000,   # how many games to play while learning
    alpha: float = 0.1,     # learning rate (how fast it updates its knowledge)
    gamma: float = 0.95,    # discount (how much it values future rewards)
    epsilon: float = 0.1,   # exploration: 10% of the time try a random move
) -> None:
    print("=== Training Reinforcement Learning agent (Grid-World Q-learning) ===")

    rng = np.random.default_rng(42)
    # Q-table: one row per cell (16), one column per action (4). Starts at zero.
    Q = np.zeros((rl_env.N_STATES, len(rl_env.ACTIONS)))

    for _ in range(episodes):
        state = rl_env.START_STATE
        for _step in range(100):   # safety cap so one game can't loop forever
            # EXPLORE vs EXPLOIT:
            if rng.random() < epsilon:
                action = int(rng.integers(len(rl_env.ACTIONS)))  # random move
            else:
                action = int(np.argmax(Q[state]))                # best known move

            # Play the move in the game.
            next_state, reward, done = rl_env.step(state, action)

            # The Q-learning update formula: nudge Q toward
            # (reward now) + (best possible value of the next cell).
            best_next = 0.0 if done else float(np.max(Q[next_state]))
            Q[state, action] += alpha * (
                reward + gamma * best_next - Q[state, action]
            )

            state = next_state
            if done:        # reached goal or fell in a hole -> game over
                break

    # Quick check: follow the learned policy from the start and print the path.
    path, _ = greedy_path(Q, rl_env.START_STATE)
    print(f" -> Greedy path from start: {path}")
    print(f" -> Reaches goal: {path[-1] == rl_env.GOAL_STATE}")
    save(Q, "rl_agent.joblib")
    print()


def greedy_path(Q: np.ndarray, start: int, max_steps: int = 50):
    """Using the trained Q-table, always pick the BEST action and record the
    route taken. Returns (list_of_cells_visited, list_of_actions_taken).
    This is what the /rl/solve endpoint uses to show the solution."""
    state = start
    states = [state]
    actions: list[int] = []
    if rl_env.is_terminal(state):
        return states, actions
    for _ in range(max_steps):
        action = int(np.argmax(Q[state]))   # best action for this cell
        next_state, _reward, done = rl_env.step(state, action)
        actions.append(action)
        states.append(next_state)
        state = next_state
        if done:
            break
    return states, actions


# This block runs only when you do `python train.py` directly.
if __name__ == "__main__":
    train_classifiers()
    train_kmeans()
    train_rl()
    print("All models trained and saved successfully!")

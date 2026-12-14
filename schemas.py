# schemas.py
# -----------------------------------------------------------------------------
# Pydantic models = the "shape" of the JSON that the API accepts.
# FastAPI uses these to AUTO-VALIDATE every incoming request: if a field is
# missing or the wrong type, FastAPI rejects it with a 422 error before our
# code ever runs. This is why we never have to write manual input checks.
# -----------------------------------------------------------------------------

from typing import Literal

from pydantic import BaseModel, Field


class IrisFeatures(BaseModel):
    """The four flower measurements. Used by ALL four classifiers
    (Decision Tree, Naive Bayes, KNN, SVM) and by K-Means clustering,
    because every one of them is trained on the Iris dataset."""

    # Field(..., ge=0) means: required (the "...") and must be >= 0.
    sepal_length: float = Field(..., ge=0, description="Sepal length in cm")
    sepal_width: float = Field(..., ge=0, description="Sepal width in cm")
    petal_length: float = Field(..., ge=0, description="Petal length in cm")
    petal_width: float = Field(..., ge=0, description="Petal width in cm")

    # 'examples' is what pre-fills the "Try it out" box in the /docs page.
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2,
                }
            ]
        }
    }

    def as_row(self) -> list[float]:
        """Turn the 4 fields into a single row [sl, sw, pl, pw] so we can
        feed it straight into a scikit-learn model (which expects a 2D array)."""
        return [
            self.sepal_length,
            self.sepal_width,
            self.petal_length,
            self.petal_width,
        ]


class RLSolveRequest(BaseModel):
    """Input for 'solve the whole maze': which cell should the agent start from?"""

    # Default 0 = top-left. le=15 because the grid has 16 cells (0..15).
    start_state: int = Field(
        0, ge=0, le=15, description="Starting grid cell (0-15), default top-left"
    )

    model_config = {"json_schema_extra": {"examples": [{"start_state": 0}]}}


class RLStepRequest(BaseModel):
    """Input for 'what is the single best move from here?'"""

    state: int = Field(..., ge=0, le=15, description="Grid cell index (0-15)")

    model_config = {"json_schema_extra": {"examples": [{"state": 0}]}}


# Literal = only these 4 strings are allowed in the URL /classify/{algorithm}.
# Anything else (e.g. /classify/random_forest) is auto-rejected with 422.
ClassifierName = Literal["decision_tree", "naive_bayes", "knn", "svm"]

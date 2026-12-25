"""Prediction schema handling for the dashboard.

Dashboard schema (columns the viewer relies on)
    error_type       Categorical, categories in this order: correct, mismatch, insertion, deletion
    error_proba      confidence of the predicted class (same meaning as with the current model)
    predicted_label  the model's raw class (SHAP uses it): an error type, or a base for a base model
    predicted_base   only for base models

Error names describe the DRAFT: "insertion" = the draft has an extra base, "deletion" = the draft
is missing base(s).

Patterns
    Facade    PredictionFacade, prepare_for_dashboard   one entry point for callers
    Strategy  ErrorTypeStrategy, BaseStrategy           how error_type is obtained from model output
    Adapter   BaseDetectionModel                        joins the base model's output with its row information
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from base_error_correction.base_polisher import classify
from base_error_correction.inference import ErrorDetectionModel

ERROR_TYPES = ("correct", "mismatch", "insertion", "deletion")
DEFAULT_CLASSES = ("A", "C", "G", "T", "-")


# ----------------------------------------------------------------- strategies
class PredictionStrategy(Protocol):
    def to_dashboard(self, table: pd.DataFrame) -> pd.DataFrame: ...


class ErrorTypeStrategy:
    """Current model: predicted_label already is the error type."""

    def to_dashboard(self, table):
        label = table["predicted_label"]
        if not isinstance(label.dtype, pd.CategoricalDtype):          # e.g. reloaded from CSV
            label = pd.Series(pd.Categorical(label.astype(str).str.lower()), index=label.index)
        table["error_type"] = label.cat.set_categories(list(ERROR_TYPES))
        return table


class BaseStrategy:
    """Base model: predicted_label is A, C, G, T or "-". The error type comes from comparing it
    with the draft base (slot 0) or with "no base there" (insertion slot, slot > 0).
    """

    def to_dashboard(self, table):
        return classify(table)


def detect_strategy(table: pd.DataFrame) -> PredictionStrategy:
    label = table["predicted_label"]
    seen = {str(v).lower() for v in label.unique()}
    if seen <= set(ERROR_TYPES):
        return ErrorTypeStrategy()
    return BaseStrategy()


# --------------------------------------------------------------------- facade
def prepare_for_dashboard(table, strategy: PredictionStrategy | None = None):
    """Idempotent. Works in place, so every holder of `table` sees error_type afterwards."""
    if table is None or not len(table) or "predicted_label" not in table:
        return table
    if "error_type" in table and isinstance(table["error_type"].dtype, pd.CategoricalDtype):
        return table
    return (strategy or detect_strategy(table)).to_dashboard(table)


class PredictionFacade:
    """Run a model and return a dashboard-ready table with one call, whichever model type is used."""

    def __init__(self, model, strategy: PredictionStrategy | None = None):
        self.model, self.strategy = model, strategy

    @classmethod
    def create(cls, model_path, kind="error_type", classes=DEFAULT_CLASSES):
        if kind == "base":
            return cls(BaseDetectionModel(model_path, classes), BaseStrategy())
        return cls(ErrorDetectionModel(model_path), ErrorTypeStrategy())

    def predict(self, *args, **kwargs):
        return prepare_for_dashboard(self.model.predict(*args, **kwargs), self.strategy)


# -------------------------------------------------------------------- adapter
class BaseDetectionModel:
    """The five-class ONNX model (A C G T -) on the table from features_v4.build_feature_table.

    The model returns probabilities only, so predict() also takes the row information
    (contig, position, slot, draft base) and returns both together with the features.
    """

    def __init__(self, model_path, classes=DEFAULT_CLASSES):
        inner = ErrorDetectionModel(model_path)                      # reuses session set-up and thread cap
        self.session, self.input_name = inner.session, inner.input_name
        self.classes = tuple(classes)

    def predict(self, meta, X, feature_names):
        width = self.session.get_inputs()[0].shape[1]
        if X.shape != (len(meta), len(feature_names)) or (isinstance(width, int) and width != X.shape[1]):
            raise ValueError(f"Model expects {width} features per row; got a {X.shape} matrix "
                             f"for {len(meta)} rows and {len(feature_names)} names")
        n, step = len(meta), 500_000
        label, confidence = np.empty(n, np.int8), np.empty(n, np.float32)
        for i in range(0, n, step):                                  # NaN is valid input: LightGBM handles it
            proba = np.asarray(self.session.run(["probabilities"], {self.input_name: X[i:i + step]})[0])
            if proba.shape[1] != len(self.classes):
                raise ValueError(f"Model returns {proba.shape[1]} classes, expected {len(self.classes)}")
            best = proba.argmax(axis=1)
            label[i:i + step], confidence[i:i + step] = best, proba[np.arange(len(best)), best]

        slot = meta["slot"].to_numpy()
        base = pd.Categorical.from_codes(meta["draft_base"].to_numpy(), categories=list("ACGTN"))
        rows = pd.DataFrame({
            "contig": pd.Categorical(meta["contig_name"]),
            "position": meta["position_1based"].to_numpy(),
            "assembly_position": meta["position_1based"].to_numpy(),
            "slot": slot,
            "draft_symbol": np.where(slot > 0, "-", base.astype(str)),
            "predicted_label": pd.Categorical.from_codes(label, categories=list(self.classes)),
            "confidence": confidence,
            "error_proba": confidence,                               # name the shared dashboard code reads
        })
        rows["predicted_base"] = rows["predicted_label"]
        return pd.concat([rows, pd.DataFrame(X, columns=list(feature_names))], axis=1)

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
    Adapter   BaseDetectionModel                        gives a base-predicting model the same predict() contract
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from base_error_correction.inference import FEATURE_COLUMNS, build_feature_table, ErrorDetectionModel

ERROR_TYPES = ("correct", "mismatch", "insertion", "deletion")
DEFAULT_CLASSES = ("A", "C", "G", "T", "-")


def _codes(series: pd.Series, categories) -> np.ndarray:
    """Codes of `series` against `categories` (-1 if unknown) without building per-row strings."""
    s = series if isinstance(series.dtype, pd.CategoricalDtype) else series.astype("category")
    return s.cat.set_categories(list(categories)).cat.codes.to_numpy()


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
    """New model: predicted_label is a base. The error type comes from comparing it with the draft base.

    "-" or "" -> the draft base is extra (insertion); a class such as "AG" = draft base + bases that
    are missing after it (deletion); any other different base is a mismatch.
    """

    DRAFTS = ("A", "C", "G", "T", "N")

    def __init__(self, classes=DEFAULT_CLASSES):
        self.classes = tuple(classes)
        self.lookup = np.array([[self._kind(d, c) for c in self.classes] for d in self.DRAFTS], np.int8)

    @staticmethod
    def _kind(draft: str, pred: str) -> int:
        if pred == draft:
            return 0
        if pred in ("-", ""):
            return 2
        if len(pred) > 1 and pred.startswith(draft):
            return 3
        return 1

    def to_dashboard(self, table):
        draft = _codes(table["assembly_base"], self.DRAFTS)
        draft = np.where(draft < 0, len(self.DRAFTS) - 1, draft)     # unknown draft base -> N
        pred = _codes(table["predicted_label"], self.classes)
        known = pred >= 0
        kind = np.where(known, self.lookup[draft, np.where(known, pred, 0)], 0)   # unknown class -> correct
        table["error_type"] = pd.Categorical.from_codes(kind, categories=list(ERROR_TYPES))
        table["predicted_base"] = table["predicted_label"]
        return table


def detect_strategy(table: pd.DataFrame) -> PredictionStrategy:
    label = table["predicted_label"]
    seen = {str(v).lower() for v in label.unique()}
    if seen <= set(ERROR_TYPES):
        return ErrorTypeStrategy()
    classes = tuple(label.cat.categories) if isinstance(label.dtype, pd.CategoricalDtype) else DEFAULT_CLASSES
    return BaseStrategy(classes)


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
            return cls(BaseDetectionModel(model_path, classes), BaseStrategy(classes))
        return cls(ErrorDetectionModel(model_path), ErrorTypeStrategy())

    def predict(self, *args, **kwargs):
        return prepare_for_dashboard(self.model.predict(*args, **kwargs), self.strategy)


# -------------------------------------------------------------------- adapter
class BaseDetectionModel:
    """Adapter: a base-predicting ONNX model behind the same predict() contract as ErrorDetectionModel.

    Output columns: predicted_label (class name), error_proba (probability of the predicted class).
    Probability columns must follow the order of `classes`.
    """

    def __init__(self, model_path, classes=DEFAULT_CLASSES):
        inner = ErrorDetectionModel(model_path)                      # reuses session set-up and thread cap
        self.session, self.input_name = inner.session, inner.input_name
        self.classes = tuple(classes)

    def predict(self, feature_table=None, *, assembly_fasta=None, illumina_bam=None,
                ont_bam=None, output_csv=None, threads=4):
        if feature_table is None:
            feature_table = build_feature_table(illumina_bam, ont_bam, assembly_fasta, output_csv=output_csv)
        cols, n, step = list(FEATURE_COLUMNS), len(feature_table), 500_000
        labels, conf = np.empty(n, np.int16), np.empty(n, np.float32)
        for i in range(0, n, step):
            X = feature_table.iloc[i:i + step][cols].to_numpy(dtype=np.float32)
            if not np.isfinite(X).all():
                raise ValueError("Feature table contains NaN or infinite feature values")
            lab, pm = self.session.run(None, {self.input_name: X})
            lab = np.asarray(lab).reshape(-1)
            m = len(lab)
            if lab.dtype.kind not in "iu":                           # class names -> class index
                lab = pd.Categorical(lab, categories=self.classes).codes
            P = pm if isinstance(pm, np.ndarray) else np.array(
                [[d.get(j, d.get(c, 0.0)) for j, c in enumerate(self.classes)] for d in pm], np.float32)
            ok = (lab >= 0) & (lab < len(self.classes))
            labels[i:i + m] = np.where(ok, lab, -1)
            conf[i:i + m] = np.where(ok, P[np.arange(m), np.where(ok, lab, 0)], 0.0)
            del X, lab, pm, P
        feature_table["assembly_position"] = feature_table["position"]
        feature_table["predicted_label"] = pd.Categorical.from_codes(labels, categories=list(self.classes))
        feature_table["error_proba"] = conf
        if output_csv is not None:
            feature_table.to_csv(output_csv, index=False)
        return feature_table

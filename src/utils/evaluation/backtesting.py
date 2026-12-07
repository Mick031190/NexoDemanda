"""Definición de folds de origen móvil expansivo (horizonte 1 semana) con protección del holdout.
Semana objetivo t -> origen t-1: el modelo solo conoce etiquetas con semana <= t-1."""
from __future__ import annotations
import pandas as pd

DEFAULT_PHASES = {"tuning": (24, 31), "comparison": (32, 39), "holdout": (40, 45)}
LAST_TRAINING_WEEK = 39


def phases_from_config(cfg: dict) -> dict:
    ph = cfg.get("phases")
    return {k: tuple(v["target_weeks"]) for k, v in ph.items()} if ph else dict(DEFAULT_PHASES)


def make_folds(phase: str, cfg: dict | None = None, allow_holdout: bool = False) -> pd.DataFrame:
    """Tabla de folds: una fila por semana objetivo. `train_label_weeks_max` = origen = t-1."""
    ph = phases_from_config(cfg or {})
    lo, hi = ph[phase]
    if phase == "holdout" and not allow_holdout:
        raise PermissionError("El holdout (semanas 40-45) solo puede abrirse en 06_final_holdout_evaluation.ipynb.")
    rows = [{"phase": phase, "target_week": t, "origin": t - 1, "train_label_weeks_max": t - 1} for t in range(lo, hi + 1)]
    return pd.DataFrame(rows)


def assert_no_holdout(weeks, last_training_week: int = LAST_TRAINING_WEEK) -> None:
    """Falla si alguna semana (de etiqueta, característica o evaluación) pertenece al holdout."""
    bad = [int(w) for w in pd.Series(list(weeks)).unique() if w > last_training_week]
    if bad:
        raise PermissionError(f"Semanas del holdout detectadas en el flujo de desarrollo: {bad}")


def validate_phase_layout(cfg: dict | None = None) -> pd.DataFrame:
    """Comprueba que las fases no se solapan, son contiguas y que el holdout comienza tras la última semana de entrenamiento."""
    ph = phases_from_config(cfg or {})
    t, c, h = ph["tuning"], ph["comparison"], ph["holdout"]
    assert t[1] + 1 == c[0], "tuning y comparación deben ser contiguas"
    assert c[1] == LAST_TRAINING_WEEK and h[0] == LAST_TRAINING_WEEK + 1, "el holdout debe empezar en la semana 40"
    return pd.DataFrame([{"phase": k, "target_from": v[0], "target_to": v[1], "origin_from": v[0] - 1, "origin_to": v[1] - 1,
                          "n_folds": v[1] - v[0] + 1} for k, v in ph.items()])

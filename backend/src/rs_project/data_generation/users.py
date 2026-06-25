"""Generate rich synthetic user profiles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rs_project.data_generation.constants import (
    AGE_ENT_SHIFT,
    AGE_EXPLORE_SHIFT,
    AGE_GROUPS,
    AGE_WEIGHTS,
    AVG_SESSION_LEN,
    AVG_SESSIONS,
    GENDER_WEIGHTS,
    GENDERS,
    TOPIC_NAMES,
    USER_TYPE_WEIGHTS,
    USER_TYPES,
)


def _dirichlet_alpha(
    user_type: str,
    primary_idx: int,
    secondary_idx: int | None,
    topic_count: int,
) -> np.ndarray:
    """
    Purpose: Build Dirichlet concentration parameters for user topic preferences.
    Inputs: `user_type: str`, `primary_idx: int`, `secondary_idx: int | None`, `topic_count: int`.
    Outputs: `np.ndarray` value produced by the workflow.
    """
    alpha = np.ones(topic_count) * 0.5
    if user_type == "specialist":
        alpha[primary_idx] = 10.0
    elif user_type == "generalist":
        alpha[primary_idx] = 4.0
        if secondary_idx is not None:
            alpha[secondary_idx] = 2.5
    else:
        alpha = np.ones(topic_count) * 1.5
    return alpha


def _beta_shifted(
    base_a: float,
    base_b: float,
    shift: float,
    rng: np.random.Generator,
) -> float:
    """
    Purpose: Sample a beta-distributed value scaled into a target range.
    Inputs: `base_a: float`, `base_b: float`, `shift: float`, `rng: np.random.Generator`.
    Outputs: `float` value produced by the workflow.
    """
    concentration = base_a + base_b
    shifted_mean = float(np.clip(base_a / concentration + shift, 0.05, 0.95))
    return float(rng.beta(shifted_mean * concentration, (1 - shifted_mean) * concentration))


def generate_users(num_users: int, seed: int = 42) -> pd.DataFrame:
    """
    Purpose: Generate synthetic user profiles and topic preferences.
    Inputs: `num_users: int`, `seed: int`.
    Outputs: `pd.DataFrame` value produced by the workflow.
    """
    rng = np.random.default_rng(seed)
    topic_count = len(TOPIC_NAMES)
    rows = []

    for user_idx in range(num_users):
        user_type = str(rng.choice(USER_TYPES, p=USER_TYPE_WEIGHTS))
        primary = str(rng.choice(TOPIC_NAMES))
        primary_idx = TOPIC_NAMES.index(primary)

        secondary = None
        secondary_idx = None
        if user_type == "generalist":
            secondary = str(rng.choice([t for t in TOPIC_NAMES if t != primary]))
            secondary_idx = TOPIC_NAMES.index(secondary)

        pref_vec = rng.dirichlet(
            _dirichlet_alpha(user_type, primary_idx, secondary_idx, topic_count)
        )
        # Derive primary/secondary from the actual draw, not the pre-draw random choice.
        sorted_idx = np.argsort(pref_vec)[::-1]
        primary_idx = int(sorted_idx[0])
        primary = TOPIC_NAMES[primary_idx]
        secondary_idx = int(sorted_idx[1]) if user_type == "generalist" else None
        secondary = TOPIC_NAMES[secondary_idx] if secondary_idx is not None else None

        age_group = str(rng.choice(AGE_GROUPS, p=AGE_WEIGHTS))
        gender = str(rng.choice(GENDERS, p=GENDER_WEIGHTS))

        explore_params = {
            "specialist": (1, 9),
            "generalist": (4, 4),
            "trend_follower": (3, 4),
        }[user_type]
        explore_rate = _beta_shifted(*explore_params, AGE_EXPLORE_SHIFT[age_group], rng)

        entertainment_params = {
            "specialist": (3, 3),
            "generalist": (3, 2.5),
            "trend_follower": (4, 2),
        }[user_type]
        entertainment_pref = _beta_shifted(
            *entertainment_params,
            AGE_ENT_SHIFT[age_group],
            rng,
        )

        avg_sessions = max(1, int(rng.poisson(AVG_SESSIONS)))
        avg_session_len = max(2, int(rng.lognormal(np.log(AVG_SESSION_LEN), 0.5)))
        watcher_score = avg_sessions + avg_session_len * 0.8

        row: dict[str, object] = {
            "user_id": user_idx,
            "user_type": user_type,
            "age_group": age_group,
            "gender": gender,
            "watcher_type": "light" if watcher_score < 12 else "medium" if watcher_score < 22 else "heavy",
            "primary_topic": primary,
            "secondary_topic": secondary if secondary else "none",
            "explore_rate": round(explore_rate, 3),
            "entertainment_pref": round(entertainment_pref, 3),
            "avg_sessions": avg_sessions,
            "avg_session_len": avg_session_len,
        }
        for topic, pref in zip(TOPIC_NAMES, pref_vec, strict=True):
            row[f"pref_{topic}"] = round(float(pref), 4)

        rows.append(row)

    return pd.DataFrame(rows)

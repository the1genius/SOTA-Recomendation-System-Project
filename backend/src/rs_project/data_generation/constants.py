"""Small shared configuration for synthetic data generation."""

from __future__ import annotations

from datetime import datetime

DAYS_WINDOW = 90
AVG_SESSIONS = 10
AVG_SESSION_LEN = 8
START_DATE = datetime(2024, 6, 1)

TOPIC_NAMES = ["TECH", "Chess", "Fitness", "Math-Science", "Cooking"]
TOPIC_WEIGHTS = {"TECH": 0.31, "Chess": 0.28, "Fitness": 0.21, "Math-Science": 0.10, "Cooking": 0.10}

TOPIC_MATCH_WEIGHT = 2.2
CTR_WEIGHT = 0.5
ENTERTAINMENT_WEIGHT = 0.6
QUALITY_WEIGHT = 0.4
POPULARITY_WEIGHT = 0.4
RECENCY_WEIGHT = 0.3
CHANNEL_MOMENTUM_WEIGHT = 0.60
NOISE_LEVEL = 0.25
RECENCY_HALF_LIFE = 60
POP_GROWTH_HALF_LIFE = 14
N_NEGATIVES = 20
SESSION_TOPIC_STAY = 0.70
REWATCH_PROB_DEFAULT = 0.04
REWATCH_PROB = {
    "Chess": 0.08,
    "Cooking": 0.07,
    "Fitness": 0.06,
    "TECH": 0.05,
    "Math-Science": 0.04,
}

USER_TYPES = ("specialist", "generalist", "trend_follower")
USER_TYPE_WEIGHTS = (0.50, 0.35, 0.15)
AGE_GROUPS = ("teen", "young_adult", "adult", "mature", "senior")
AGE_WEIGHTS = (0.08, 0.22, 0.30, 0.27, 0.13)
AGE_ENT_SHIFT = {"teen": 0.10, "young_adult": 0.05, "adult": 0.00, "mature": -0.04, "senior": -0.08}
AGE_EXPLORE_SHIFT = {"teen": 0.06, "young_adult": 0.03, "adult": 0.00, "mature": -0.02, "senior": -0.04}
GENDERS = ("male", "female", "nonbinary")
GENDER_WEIGHTS = (0.48, 0.48, 0.04)

USER_TYPE_SCORE_MULTS = {
    "specialist": (1.3, 0.8, 1.0, 1.0, 0.5, 0.3, 1.0),
    "generalist": (1.0, 1.0, 1.0, 1.0, 0.8, 0.6, 1.0),
    "trend_follower": (0.4, 1.3, 0.8, 0.6, 1.8, 1.6, 0.8),
}

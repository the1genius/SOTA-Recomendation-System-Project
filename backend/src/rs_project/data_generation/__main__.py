"""RS Project — Synthetic Dataset Generator (v9)
================================================
Generates:
  1. videos.csv        — observable video features (training-safe)
     videos_debug.csv  — all columns including generator internals
  2. users.csv         — rich user profiles with concept affinities
  3. interactions.csv  — watch events with session structure + negatives

Run:
    cd backend
    python -m rs_project.data_generation           # synthetic (default)
    python -m rs_project.data_generation.youtube_fetch  # real YouTube data

Scale via .env / environment:
    SYNTHETIC_NUM_VIDEOS=6000
    SYNTHETIC_NUM_USERS=15000
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from rs_project.config import settings

# ── Config ────────────────────────────────────────────────────────────────────

SEED            = settings.random_seed
NUM_VIDEOS      = getattr(settings, "synthetic_num_videos", 500)
NUM_USERS       = getattr(settings, "synthetic_num_users", 1000)
DAYS_WINDOW     = 90
AVG_SESSIONS    = 10
AVG_SESSION_LEN = 8

START_DATE = datetime(2024, 6, 1)

TOPIC_MATCH_WEIGHT      = 2.2
CTR_WEIGHT              = 0.5
ENTERTAINMENT_WEIGHT    = 0.6
QUALITY_WEIGHT          = 0.4
POPULARITY_WEIGHT       = 0.4
RECENCY_WEIGHT          = 0.3
CHANNEL_MOMENTUM_WEIGHT = 0.60
NOISE_LEVEL             = 0.25
RECENCY_HALF_LIFE       = 60
POP_GROWTH_HALF_LIFE    = 14
N_NEGATIVES             = 20
SESSION_TOPIC_STAY      = 0.70

REWATCH_PROB = {
    "Music": 0.12, "Gaming": 0.08, "Tech": 0.06,
    "Fitness": 0.05, "Science": 0.04, "Education": 0.03,
}
REWATCH_PROB_DEFAULT = 0.04

# [FIX 18] Explicit stable topic order — never derived from unique().
TOPIC_NAMES = ["Tech", "Science", "Gaming", "Fitness", "Music", "Education"]

rng = np.random.default_rng(SEED)
random.seed(SEED)

# ── Entertainment scores per channel ─────────────────────────────────────────

CHANNEL_ENTERTAINMENT = {
    "Fireship": 0.78, "Traversy Media": 0.52, "Computerphile": 0.28,
    "Tech With Tim": 0.48, "ThePrimeagen": 0.72,
    "Veritasium": 0.68, "Kurzgesagt": 0.82, "3Blue1Brown": 0.22,
    "Numberphile": 0.28, "Physics Girl": 0.58,
    "Markiplier": 0.97, "Jacksepticeye": 0.95, "videogamedunkey": 0.93,
    "IGN": 0.75, "Game Theory": 0.68,
    "Jeff Nippard": 0.28, "Athlean-X": 0.44, "Hybrid Calisthenics": 0.58,
    "Renaissance Periodization": 0.20, "MindPump": 0.62,
    "Rick Beato": 0.58, "Adam Neely": 0.44, "Andrew Huang": 0.80,
    "Paul Davids": 0.50, "Signals Music Studio": 0.30,
    "CrashCourse": 0.62, "TED-Ed": 0.35, "Wendover Productions": 0.52,
    "CGP Grey": 0.82, "Tom Scott": 0.88,
}

TOPICS = {
    "Tech":      {"channels": ["Fireship","Traversy Media","Computerphile","Tech With Tim","ThePrimeagen"], "weight": 0.25},
    "Science":   {"channels": ["Veritasium","Kurzgesagt","3Blue1Brown","Numberphile","Physics Girl"],      "weight": 0.20},
    "Gaming":    {"channels": ["Markiplier","Jacksepticeye","videogamedunkey","IGN","Game Theory"],        "weight": 0.20},
    "Fitness":   {"channels": ["Jeff Nippard","Athlean-X","Hybrid Calisthenics","Renaissance Periodization","MindPump"], "weight": 0.15},
    "Music":     {"channels": ["Rick Beato","Adam Neely","Andrew Huang","Paul Davids","Signals Music Studio"], "weight": 0.12},
    "Education": {"channels": ["CrashCourse","TED-Ed","Wendover Productions","CGP Grey","Tom Scott"],      "weight": 0.08},
}

TITLE_TEMPLATES = {
    "Tech":      ["{lang} in {time}!", "Why {thing} changed everything", "I built {thing} from scratch",
                  "Stop using {lang}", "{lang} vs {lang2}: the truth"],
    "Science":   ["Why {thing} is impossible", "The {thing} paradox explained",
                  "What if {thing} disappeared", "{thing} is weirder than you think"],
    "Gaming":    ["I played {game} for {n} hours", "This {game} broke me",
                  "{game} is a masterpiece", "Why {game} failed"],
    "Fitness":   ["The perfect {n}-day workout split", "Why you're not building muscle",
                  "I tried {thing} for {n} weeks", "{n} exercises for {muscle}"],
    "Music":     ["How {artist} writes a hit", "Why this {thing} chord works",
                  "I analyzed {n} songs to find {thing}", "Music theory nobody teaches"],
    "Education": ["The {thing} nobody talks about", "How {thing} actually works",
                  "Why {thing} changed history", "The {n}-minute guide to {thing}"],
}

FILL_WORDS = {
    "lang": ["Python","Rust","TypeScript","Go","C++"],
    "lang2": ["JavaScript","Kotlin","Swift","Java"],
    "time": ["100 seconds","10 minutes","one day"],
    "thing": ["AI","the internet","quantum computing","recursion","gravity","evolution","machine learning"],
    "game": ["Elden Ring","Minecraft","Dark Souls","Celeste","Hollow Knight"],
    "n": ["3","5","7","30","100"],
    "muscle": ["legs","back","shoulders","core","chest"],
    "exercise": ["squats","bench press","deadlifts","pull-ups"],
    "artist": ["Billie Eilish","Radiohead","Hans Zimmer","The Beatles"],
    "genre": ["jazz","metal","lo-fi","classical"],
}

# ── Concepts ──────────────────────────────────────────────────────────────────

TOPIC_CONCEPTS = {
    "Tech":      ["ai_ml","web_dev","systems_programming","open_source"],
    "Science":   ["ai_ml","physics","math_foundations","space_exploration"],
    "Gaming":    ["souls_games","speedrunning","game_design","retro_gaming"],
    "Fitness":   ["strength_training","calisthenics","nutrition_science","cardio"],
    "Music":     ["music_theory","guitar","electronic_production","songwriting"],
    "Education": ["history","economics","psychology","math_foundations"],
}

VIDEO_CONCEPT_PROB = 0.30
CONCEPT_WEIGHT     = 0.35
USER_CONCEPT_PROB  = 0.35

# [FIX 25] Only training-observable columns exported to videos.csv.
TRAINING_VIDEO_COLUMNS = [
    "video_id","channel_name","topic","concepts","title","description",
    "duration_sec","view_count","ctr","avd_sec","avd_fraction",
    "entertainment_score","publish_date",
    # API-facing aliases
    "click_score","watch_score","thumbnail_url",
]


def _assign_video_concepts(topic: str) -> str:
    if rng.random() > VIDEO_CONCEPT_PROB:
        return "none"
    pool = TOPIC_CONCEPTS.get(topic, [])
    if not pool:
        return "none"
    n = 1 if rng.random() < 0.75 else 2
    chosen = rng.choice(pool, size=min(n, len(pool)), replace=False)
    return "|".join(chosen.tolist())


def _assign_user_concepts(primary: str, secondary: str | None) -> str:
    if rng.random() > USER_CONCEPT_PROB:
        return "none"
    primary_pool   = TOPIC_CONCEPTS.get(primary, [])
    secondary_pool = TOPIC_CONCEPTS.get(secondary, []) if secondary else []
    n = rng.choice([1, 2, 3], p=[0.55, 0.30, 0.15])
    chosen: set[str] = set()
    for _ in range(n):
        pool = secondary_pool if secondary_pool and rng.random() < 0.20 else primary_pool
        if pool:
            chosen.add(str(rng.choice(pool)))
    return "|".join(sorted(chosen)) if chosen else "none"


def _make_title(topic: str) -> str:
    template = random.choice(TITLE_TEMPLATES[topic])
    for key, options in FILL_WORDS.items():
        if "{" + key + "}" in template:
            template = template.replace("{" + key + "}", random.choice(options), 1)
    return template


def softmax(scores: np.ndarray, temp: float = 0.8) -> np.ndarray:
    s = scores / max(temp, 1e-8)
    s = s - np.max(s)
    e = np.exp(s)
    return e / (np.sum(e) + 1e-9)


def logit(p: np.ndarray | float, eps: float = 1e-6) -> float | np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


# ── Step 1: Video catalog ─────────────────────────────────────────────────────

def generate_videos(n: int) -> pd.DataFrame:
    topic_names   = TOPIC_NAMES
    topic_weights = [TOPICS[t]["weight"] for t in topic_names]
    rows = []

    for i in range(n):
        topic   = str(rng.choice(topic_names, p=topic_weights))
        channel = str(random.choice(TOPICS[topic]["channels"]))

        tier = rng.random()
        if tier < 0.60:
            days_before = int(rng.integers(91, 731))
        elif tier < 0.85:
            days_before = int(rng.integers(14, 91))
        else:
            days_before = int(rng.integers(-(DAYS_WINDOW - 5), 14))

        publish_date      = START_DATE - timedelta(days=days_before)
        age_days_at_start = days_before

        duration = int(rng.integers(60, 600) if rng.random() < 0.4 else rng.integers(600, 3600))
        view_count = int(min(rng.pareto(1.2) * 5_000 + 100, 50_000_000))

        base_quality = float(rng.beta(4, 3))
        ctr          = float(np.clip(rng.normal(0.06 + 0.04 * base_quality, 0.025), 0.02, 0.15))
        avd_fraction = float(np.clip(rng.normal(0.45 + 0.25 * base_quality, 0.12), 0.05, 0.95))
        avd_seconds  = int(avd_fraction * duration)

        quality_score    = float(np.clip(
            0.4 * base_quality + 0.35 * avd_fraction + 0.15 * (ctr / 0.15) + 0.10 * rng.random(), 0, 1
        ))
        ent_score        = float(np.clip(
            rng.normal(CHANNEL_ENTERTAINMENT.get(channel, 0.5), 0.05), 0.0, 1.0
        ))
        recency_at_start = float(np.exp(-np.log(2) * max(age_days_at_start, 0) / RECENCY_HALF_LIFE))
        concepts         = _assign_video_concepts(topic)

        rows.append({
            "video_id":            i,
            "channel_name":        channel,
            "topic":               topic,
            "concepts":            concepts,
            "title":               _make_title(topic),
            "description":         f"A {topic.lower()} video from {channel}.",
            "duration_sec":        duration,
            "view_count":          view_count,
            "ctr":                 round(ctr, 4),
            "avd_sec":             avd_seconds,
            "avd_fraction":        round(avd_fraction, 3),
            "entertainment_score": round(ent_score, 3),
            "publish_date":        publish_date.strftime("%Y-%m-%d"),
            # API-facing aliases (match youtube_fetch schema)
            "click_score":         round(ctr, 4),
            "watch_score":         round(avd_fraction, 3),
            "thumbnail_url":       "",
            # Debug / generator internals
            "age_days_at_start":   age_days_at_start,
            "quality_score":       round(quality_score, 3),
            "pop_score":           0.0,
            "recency_at_start":    round(recency_at_start, 4),
            "ctr_logit":           round(float(logit(ctr)), 4),
        })

    df = pd.DataFrame(rows)
    df["pop_score"] = df["view_count"].rank(pct=True).round(4)
    return df


# ── Step 2: User profiles ─────────────────────────────────────────────────────

USER_TYPES        = ["specialist", "generalist", "trend_follower"]
USER_TYPE_WEIGHTS = [0.50, 0.35, 0.15]
AGE_GROUPS        = ["teen", "young_adult", "adult", "mature", "senior"]
AGE_WEIGHTS       = [0.08, 0.22, 0.30, 0.27, 0.13]
AGE_ENT_SHIFT     = {"teen": +0.10, "young_adult": +0.05, "adult": 0.00, "mature": -0.04, "senior": -0.08}
AGE_EXPLORE_SHIFT = {"teen": +0.06, "young_adult": +0.03, "adult": 0.00, "mature": -0.02, "senior": -0.04}
GENDERS           = ["male", "female", "nonbinary"]
GENDER_WEIGHTS    = [0.48, 0.48, 0.04]


def _dirichlet_alpha(user_type: str, pri: int, sec: int | None, K: int) -> np.ndarray:
    alpha = np.ones(K) * 0.5
    if user_type == "specialist":
        alpha[pri] = 10.0
    elif user_type == "generalist":
        alpha[pri] = 4.0
        if sec is not None:
            alpha[sec] = 2.5
    else:
        alpha = np.ones(K) * 1.5
    return alpha


def _watcher_type(n_sessions: int, sess_len: int) -> str:
    score = n_sessions + sess_len * 0.8
    if score < 12:
        return "light"
    elif score < 22:
        return "medium"
    return "heavy"


def generate_users(n: int) -> pd.DataFrame:
    topic_names = TOPIC_NAMES
    K = len(topic_names)
    rows = []

    for i in range(n):
        user_type = str(rng.choice(USER_TYPES, p=USER_TYPE_WEIGHTS))
        primary   = str(rng.choice(topic_names))
        pri_idx   = topic_names.index(primary)

        secondary, sec_idx = None, None
        if user_type == "generalist":
            secondary = str(rng.choice([t for t in topic_names if t != primary]))
            sec_idx   = topic_names.index(secondary)

        pref_vec  = rng.dirichlet(_dirichlet_alpha(user_type, pri_idx, sec_idx, K))
        age_group = str(rng.choice(AGE_GROUPS, p=AGE_WEIGHTS))
        gender    = str(rng.choice(GENDERS, p=GENDER_WEIGHTS))

        def _beta_shifted(base_a, base_b, shift):
            conc = base_a + base_b
            new_mean = float(np.clip(base_a / conc + shift, 0.05, 0.95))
            return float(rng.beta(new_mean * conc, (1 - new_mean) * conc))

        explore_params = {"specialist": (1, 9), "generalist": (4, 4), "trend_follower": (3, 4)}[user_type]
        explore_rate   = _beta_shifted(*explore_params, AGE_EXPLORE_SHIFT[age_group])

        ent_params = {"specialist": (3, 3), "generalist": (3, 2.5), "trend_follower": (4, 2)}[user_type]
        ent_pref   = _beta_shifted(*ent_params, AGE_ENT_SHIFT[age_group])

        n_sessions  = max(1, int(rng.poisson(AVG_SESSIONS)))
        n_sess_len  = max(2, int(rng.lognormal(np.log(AVG_SESSION_LEN), 0.5)))

        row: dict = {
            "user_id":            i,
            "user_type":          user_type,
            "age_group":          age_group,
            "gender":             gender,
            "watcher_type":       _watcher_type(n_sessions, n_sess_len),
            "primary_topic":      primary,
            "secondary_topic":    secondary if secondary else "none",
            "explore_rate":       round(explore_rate, 3),
            "entertainment_pref": round(ent_pref, 3),
            "user_concepts":      _assign_user_concepts(primary, secondary),
            "avg_sessions":       n_sessions,
            "avg_session_len":    n_sess_len,
        }
        for t, p in zip(topic_names, pref_vec):
            row[f"pref_{t}"] = round(float(p), 4)

        rows.append(row)

    return pd.DataFrame(rows)


# ── Step 3: Interactions ──────────────────────────────────────────────────────

USER_TYPE_SCORE_MULTS = {
    #                     topic  ctr  ent  quality  pop   recency  momentum
    "specialist":        (1.3,  0.8,  1.0,   1.0,   0.5,   0.3,    1.0),
    "generalist":        (1.0,  1.0,  1.0,   1.0,   0.8,   0.6,    1.0),
    "trend_follower":    (0.4,  1.3,  0.8,   0.6,   1.8,   1.6,    0.8),
}


def generate_interactions(videos_df: pd.DataFrame, users_df: pd.DataFrame) -> pd.DataFrame:
    topic_names = TOPIC_NAMES
    K = len(topic_names)

    topic_video_idx   = {t: videos_df[videos_df["topic"] == t].index.tolist() for t in topic_names}
    channel_video_idx = {ch: grp.index.tolist() for ch, grp in videos_df.groupby("channel_name")}

    vid_quality      = videos_df["quality_score"].values
    vid_pop          = videos_df["pop_score"].values
    vid_topic        = videos_df["topic"].values
    vid_channel      = videos_df["channel_name"].values
    vid_avd          = videos_df["avd_fraction"].values
    vid_ids          = videos_df["video_id"].values
    vid_ctr_logit    = videos_df["ctr_logit"].values
    vid_ent          = videos_df["entertainment_score"].values
    vid_duration     = videos_df["duration_sec"].values
    vid_publish      = pd.to_datetime(videos_df["publish_date"]).values.astype("datetime64[D]")

    topic_to_idx  = {t: i for i, t in enumerate(topic_names)}
    vid_topic_idx = np.array([topic_to_idx[t] for t in vid_topic], dtype=np.int32)
    other_topics  = {t: [o for o in topic_names if o != t] for t in topic_names}

    vid_concepts = [
        set(c.split("|")) if (c and c != "none") else set()
        for c in videos_df["concepts"].values
    ]

    pref_cols = [f"pref_{t}" for t in topic_names]
    interactions = []

    for user in users_df.itertuples(index=False):
        user_id      = int(user.user_id)
        explore      = float(user.explore_rate)
        n_sessions   = int(user.avg_sessions)
        base_len     = int(user.avg_session_len)
        ent_pref     = float(user.entertainment_pref)
        user_type    = str(user.user_type)

        pref_vec = np.array([getattr(user, c) for c in pref_cols], dtype=float)
        pref_vec /= pref_vec.sum()

        raw_uc = getattr(user, "user_concepts", "none")
        user_concepts = set(raw_uc.split("|")) if (raw_uc and raw_uc != "none") else set()

        m_topic, m_ctr, m_ent, m_quality, m_pop, m_recency, m_momentum = USER_TYPE_SCORE_MULTS[user_type]

        session_days = sorted(rng.integers(0, DAYS_WINDOW, size=n_sessions).tolist())
        seen_ever: set[int] = set()

        for sess_idx, day_offset in enumerate(session_days):
            # [FIX 19] Diurnal session start time
            if rng.random() < 0.65:
                start_hour = int(np.clip(rng.normal(21, 2), 17, 23))
            else:
                start_hour = int(np.clip(rng.normal(15, 3), 7, 17))

            sess_date    = START_DATE + timedelta(days=int(day_offset), hours=start_hour, minutes=int(rng.integers(0, 60)))
            sess_len     = min(max(1, int(rng.lognormal(np.log(base_len), 0.4))), 30)
            sess_id      = f"{user_id}_s{sess_idx}"
            is_explore   = rng.random() < explore
            minute_cursor = 0
            last_channel: str | None = None
            watched_session: set[int] = set()

            # [FIX 24] Session intent
            if not is_explore:
                session_topic = topic_names[int(rng.choice(K, p=pref_vec))]
            else:
                session_topic = None

            for step in range(sess_len):
                # ── Topic selection ───────────────────────────────────────────
                if is_explore:
                    blend = 0.3 * pref_vec + 0.7 * np.ones(K) / K
                    blend /= blend.sum()
                    step_topic = topic_names[int(rng.choice(K, p=blend))]
                else:
                    if rng.random() < SESSION_TOPIC_STAY:
                        step_topic = session_topic  # type: ignore[assignment]
                    else:
                        perturb = rng.dirichlet(np.ones(K) * 0.3)
                        blend   = (0.9 * pref_vec + 0.1 * perturb)
                        blend  /= blend.sum()
                        step_topic = topic_names[int(rng.choice(K, p=blend))]
                        session_topic = step_topic

                # ── Build candidate set ───────────────────────────────────────
                primary_pool = topic_video_idx.get(step_topic, [])
                if not primary_pool:
                    continue

                n_main  = min(35, len(primary_pool))
                main_c  = rng.choice(primary_pool, size=n_main, replace=False).tolist()
                cross_c = []
                for _ in range(8):
                    ot   = str(rng.choice(other_topics[step_topic]))
                    pool = topic_video_idx.get(ot, [])
                    if pool:
                        cross_c.append(int(rng.choice(pool)))

                ch_c = []
                if last_channel:
                    ch_pool = [x for x in channel_video_idx.get(last_channel, []) if x not in watched_session]
                    if ch_pool:
                        ch_c = rng.choice(ch_pool, size=min(3, len(ch_pool)), replace=False).tolist()

                # [FIX 23] Rewatch logic
                raw = list(set(main_c + cross_c + ch_c) - watched_session)
                eligible = []
                for idx in raw:
                    if idx in seen_ever:
                        if rng.random() < REWATCH_PROB.get(str(vid_topic[idx]), REWATCH_PROB_DEFAULT):
                            eligible.append(idx)
                    else:
                        eligible.append(idx)

                if not eligible:
                    continue

                cands = np.array(eligible, dtype=int)

                # ── Mask future videos ────────────────────────────────────────
                sess_np    = np.datetime64(sess_date.date(), "D")
                dyn_age    = (sess_np - vid_publish[cands]).astype(int)
                mask       = dyn_age >= 0
                if not mask.any():
                    continue
                cands    = cands[mask]
                dyn_age  = dyn_age[mask]

                dyn_recency = np.exp(-np.log(2) * dyn_age / RECENCY_HALF_LIFE)
                pop_factor  = 1.0 - np.exp(-np.log(2) * dyn_age / POP_GROWTH_HALF_LIFE)
                dyn_pop     = vid_pop[cands] * pop_factor

                # ── Score ─────────────────────────────────────────────────────
                cand_topic_idx = vid_topic_idx[cands]
                personalization = pref_vec[cand_topic_idx] + 0.5 * (vid_topic[cands] == step_topic).astype(float)
                ent_match       = 1.0 - np.abs(vid_ent[cands] - ent_pref)

                concept_match = np.zeros(len(cands))
                if user_concepts:
                    concept_match = np.array(
                        [len(user_concepts & vid_concepts[c]) / max(len(user_concepts), 1) for c in cands]
                    )

                ch_boost = (vid_channel[cands] == last_channel).astype(float) if last_channel else np.zeros(len(cands))
                noise    = rng.normal(0, NOISE_LEVEL, size=len(cands))

                score = (
                    m_topic    * TOPIC_MATCH_WEIGHT      * personalization
                    + m_ctr    * CTR_WEIGHT              * vid_ctr_logit[cands]
                    + m_ent    * ENTERTAINMENT_WEIGHT    * ent_match
                    + CONCEPT_WEIGHT                     * concept_match
                    + m_quality* QUALITY_WEIGHT          * vid_quality[cands]
                    + m_pop    * POPULARITY_WEIGHT       * dyn_pop
                    + m_recency* RECENCY_WEIGHT          * dyn_recency
                    + m_momentum*CHANNEL_MOMENTUM_WEIGHT * ch_boost
                    + noise
                )

                # ── Select winner ─────────────────────────────────────────────
                probs       = softmax(score)
                chosen_pos  = int(rng.choice(len(cands), p=probs))
                chosen_cand = int(cands[chosen_pos])

                # ── [FIX 22] Score-sorted negatives from bottom half ──────────
                sorted_pos = np.argsort(score)
                half       = len(sorted_pos) // 2
                bottom     = [p for p in sorted_pos[:half] if p != chosen_pos]
                n_neg      = min(N_NEGATIVES, len(bottom))
                if n_neg > 0:
                    neg_ids = "|".join(str(int(vid_ids[cands[p]])) for p in rng.choice(bottom, size=n_neg, replace=False))
                else:
                    neg_ids = "none"

                # ── Watch fraction & liked ────────────────────────────────────
                wf        = float(np.clip(rng.normal(vid_avd[chosen_cand], 0.15), 0.0, 1.0))
                like_prob = 0.7 * wf + 0.3 * float(np.clip(0.5 + rng.normal(0, 0.20), 0, 1))
                liked     = int(rng.random() < like_prob)

                # ── Timestamp ─────────────────────────────────────────────────
                ts = sess_date + timedelta(minutes=minute_cursor)
                minute_cursor += max(1, int(vid_duration[chosen_cand] * wf / 60)) + int(rng.integers(1, 4))

                interactions.append({
                    "user_id":             user_id,
                    "video_id":            int(vid_ids[chosen_cand]),
                    "session_id":          sess_id,
                    "step":                step,
                    "timestamp":           ts.strftime("%Y-%m-%d %H:%M"),
                    "watch_fraction":      round(wf, 3),
                    "liked":               liked,
                    "negatives":           neg_ids,
                    "candidate_pool_size": len(cands),
                })

                watched_session.add(chosen_cand)
                seen_ever.add(chosen_cand)
                last_channel = str(vid_channel[chosen_cand])

    return pd.DataFrame(interactions)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    out = settings.datasets_dir
    out.mkdir(parents=True, exist_ok=True)

    print(f"Generating {NUM_VIDEOS} videos …")
    videos_df = generate_videos(NUM_VIDEOS)
    videos_df[TRAINING_VIDEO_COLUMNS].to_csv(out / "videos.csv", index=False)
    videos_df.to_csv(out / "videos_debug.csv", index=False)
    print(f"  → {len(videos_df)} videos  (training: videos.csv, debug: videos_debug.csv)")

    print(f"Generating {NUM_USERS} users …")
    users_df = generate_users(NUM_USERS)
    users_df.to_csv(out / "users.csv", index=False)
    print(f"  → {len(users_df)} users")

    print("Generating interactions …")
    ixn_df = generate_interactions(videos_df, users_df)
    ixn_df.to_csv(out / "interactions.csv", index=False)
    print(f"  → {len(ixn_df)} interactions  "
          f"({ixn_df['session_id'].nunique()} sessions, "
          f"{ixn_df['user_id'].nunique()} active users)")

    print("Done.")


if __name__ == "__main__":
    main()

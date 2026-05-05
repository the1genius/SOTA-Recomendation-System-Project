from __future__ import annotations

import random
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from rs_project.pipeline.synthetic_config import (
    CHANNEL_ENTERTAINMENT,
    FILL_WORDS,
    TITLE_TEMPLATES,
    TOPIC_CONCEPTS,
    TOPIC_NAMES,
    TOPICS,
    TRAINING_VIDEO_COLUMNS,
    SyntheticConfig,
)

USER_TYPES = ["specialist", "generalist", "trend_follower"]
USER_TYPE_WEIGHTS = [0.50, 0.35, 0.15]
AGE_GROUPS = ["teen", "young_adult", "adult", "mature", "senior"]
AGE_WEIGHTS = [0.08, 0.22, 0.30, 0.27, 0.13]
AGE_ENT_SHIFT = {"teen": 0.10, "young_adult": 0.05, "adult": 0.0, "mature": -0.04, "senior": -0.08}
AGE_EXPLORE_SHIFT = {
    "teen": 0.06,
    "young_adult": 0.03,
    "adult": 0.0,
    "mature": -0.02,
    "senior": -0.04,
}
GENDERS = ["male", "female", "nonbinary"]
GENDER_WEIGHTS = [0.48, 0.48, 0.04]
REWATCH_PROB = {"Music": 0.12, "Gaming": 0.08, "Tech": 0.06, "Fitness": 0.05, "Science": 0.04, "Education": 0.03}
USER_TYPE_SCORE_MULTS = {
    "specialist": (1.3, 0.8, 1.0, 1.0, 0.5, 0.3, 1.0),
    "generalist": (1.0, 1.0, 1.0, 1.0, 0.8, 0.6, 1.0),
    "trend_follower": (0.4, 1.3, 0.8, 0.6, 1.8, 1.6, 0.8),
}

GENERATOR_INTERNAL_VIDEO_COLUMNS = {
    "quality_score",
    "pop_score",
    "recency_at_start",
    "ctr_logit",
    "age_days_at_start",
    "concept_set",
}


class SyntheticDatasetGenerator:
    def __init__(self, config: SyntheticConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        random.seed(config.seed)

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        videos = self.generate_videos(self.config.num_videos)
        users = self.generate_users(self.config.num_users)
        interactions = self.generate_interactions(videos, users)
        return videos, users, interactions

    def save(self, output_dir: Path) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        videos, users, interactions = self.generate()
        paths = {
            "videos": output_dir / "videos.csv",
            "videos_debug": output_dir / "videos_debug.csv",
            "users": output_dir / "users.csv",
            "interactions": output_dir / "interactions.csv",
        }
        videos[TRAINING_VIDEO_COLUMNS].to_csv(paths["videos"], index=False)
        videos.to_csv(paths["videos_debug"], index=False)
        users.to_csv(paths["users"], index=False)
        interactions.to_csv(paths["interactions"], index=False)
        return paths

    def generate_from_videos(self, videos: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        videos_debug = self.prepare_videos_for_interaction_generation(videos)
        topic_names = sorted(videos_debug["topic"].astype(str).unique().tolist())
        users = self.generate_users(self.config.num_users, topic_names=topic_names)
        interactions = self.generate_interactions(videos_debug, users, topic_names=topic_names)
        return videos_debug, users, interactions

    def save_from_videos(self, videos: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        videos_debug, users, interactions = self.generate_from_videos(videos)
        paths = {
            "videos": output_dir / "videos.csv",
            "videos_debug": output_dir / "videos_debug.csv",
            "users": output_dir / "users.csv",
            "interactions": output_dir / "interactions.csv",
        }
        observable_columns = [
            column for column in videos_debug.columns if column not in GENERATOR_INTERNAL_VIDEO_COLUMNS
        ]
        videos_debug[observable_columns].to_csv(paths["videos"], index=False)
        videos_debug.to_csv(paths["videos_debug"], index=False)
        users.to_csv(paths["users"], index=False)
        interactions.to_csv(paths["interactions"], index=False)
        return paths

    def prepare_videos_for_interaction_generation(self, videos: pd.DataFrame) -> pd.DataFrame:
        missing = set(TRAINING_VIDEO_COLUMNS) - set(videos.columns)
        if missing:
            raise ValueError(f"videos.csv is missing required columns: {sorted(missing)}")
        df = videos.reset_index(drop=True).copy()
        df["concepts"] = df["concepts"].fillna("none").replace("", "none")
        df["description"] = df["description"].fillna("")
        df["publish_date"] = pd.to_datetime(df["publish_date"]).dt.strftime("%Y-%m-%d")
        publish_dates = pd.to_datetime(df["publish_date"])
        df["age_days_at_start"] = (pd.Timestamp(self.config.start_date) - publish_dates).dt.days
        df["pop_score"] = df["view_count"].rank(pct=True).round(4)
        df["recency_at_start"] = (
            np.exp(
                -np.log(2)
                * np.maximum(df["age_days_at_start"].to_numpy(dtype=float), 0)
                / self.config.recency_half_life
            )
        ).round(4)
        df["ctr_logit"] = df["ctr"].apply(self._logit).round(4)
        quality_estimate = (
            0.45 * df["avd_fraction"].astype(float)
            + 0.25 * np.clip(df["ctr"].astype(float) / 0.16, 0, 1)
            + 0.20 * df["pop_score"].astype(float)
            + 0.10 * df["entertainment_score"].astype(float)
        )
        df["quality_score"] = np.clip(quality_estimate, 0, 1).round(3)
        return df

    def generate_videos(self, n: int) -> pd.DataFrame:
        topic_weights = [TOPICS[t]["weight"] for t in TOPIC_NAMES]
        rows = []
        for i in range(1, n + 1):
            topic = str(self.rng.choice(TOPIC_NAMES, p=topic_weights))
            channel = random.choice(TOPICS[topic]["channels"])
            age_at_start = self._sample_age_at_start()
            publish_date = self.config.start_date - timedelta(days=age_at_start)
            duration = int(self.rng.integers(60, 600) if self.rng.random() < 0.4 else self.rng.integers(600, 3600))
            view_count = int(min(self.rng.pareto(1.2) * 5_000 + 100, 50_000_000))
            base_quality = float(self.rng.beta(4, 3))
            ctr = float(np.clip(self.rng.normal(0.06 + 0.04 * base_quality, 0.025), 0.02, 0.15))
            avd_fraction = float(np.clip(self.rng.normal(0.45 + 0.25 * base_quality, 0.12), 0.05, 0.95))
            entertainment = float(np.clip(self.rng.normal(CHANNEL_ENTERTAINMENT.get(channel, 0.5), 0.05), 0.0, 1.0))
            rows.append(
                {
                    "video_id": f"V{i:05d}",
                    "channel_name": channel,
                    "topic": topic,
                    "concepts": self._video_concepts(topic),
                    "title": self._title(topic),
                    "description": f"A {topic.lower()} video from {channel}.",
                    "duration_sec": duration,
                    "view_count": view_count,
                    "ctr": round(ctr, 4),
                    "avd_sec": int(avd_fraction * duration),
                    "avd_fraction": round(avd_fraction, 3),
                    "entertainment_score": round(entertainment, 3),
                    "publish_date": publish_date.strftime("%Y-%m-%d"),
                    "age_days_at_start": age_at_start,
                    "quality_score": round(float(np.clip(0.4 * base_quality + 0.35 * avd_fraction + 0.15 * (ctr / 0.15) + 0.10 * self.rng.random(), 0, 1)), 3),
                    "pop_score": 0.0,
                    "recency_at_start": round(float(np.exp(-np.log(2) * max(age_at_start, 0) / self.config.recency_half_life)), 4),
                    "ctr_logit": round(float(self._logit(ctr)), 4),
                }
            )
        df = pd.DataFrame(rows)
        df["pop_score"] = df["view_count"].rank(pct=True).round(4)
        return df

    def generate_users(self, n: int, topic_names: list[str] | None = None) -> pd.DataFrame:
        topic_names = topic_names or TOPIC_NAMES
        rows = []
        for i in range(1, n + 1):
            user_type = str(self.rng.choice(USER_TYPES, p=USER_TYPE_WEIGHTS))
            primary = str(self.rng.choice(topic_names))
            secondary = None
            if user_type == "generalist" and len(topic_names) > 1:
                secondary = str(self.rng.choice([t for t in topic_names if t != primary]))
            pref_vec = self.rng.dirichlet(self._dirichlet_alpha(user_type, primary, secondary, topic_names))
            age_group = str(self.rng.choice(AGE_GROUPS, p=AGE_WEIGHTS))
            explore_rate = self._shifted_beta({"specialist": (1, 9), "generalist": (4, 4), "trend_follower": (3, 4)}[user_type], AGE_EXPLORE_SHIFT[age_group])
            entertainment_pref = self._shifted_beta({"specialist": (3, 3), "generalist": (3, 2.5), "trend_follower": (4, 2)}[user_type], AGE_ENT_SHIFT[age_group])
            avg_sessions = max(1, int(self.rng.poisson(self.config.avg_sessions)))
            avg_session_len = max(2, int(self.rng.lognormal(np.log(self.config.avg_session_len), 0.5)))
            row = {
                "user_id": f"U{i:05d}",
                "user_type": user_type,
                "age_group": age_group,
                "gender": str(self.rng.choice(GENDERS, p=GENDER_WEIGHTS)),
                "watcher_type": self._watcher_type(avg_sessions, avg_session_len),
                "primary_topic": primary,
                "secondary_topic": secondary or "none",
                "explore_rate": round(float(explore_rate), 3),
                "entertainment_pref": round(float(entertainment_pref), 3),
                "user_concepts": self._user_concepts(primary, secondary),
                "avg_sessions": avg_sessions,
                "avg_session_len": avg_session_len,
            }
            row.update({f"pref_{topic}": round(float(value), 4) for topic, value in zip(topic_names, pref_vec)})
            rows.append(row)
        return pd.DataFrame(rows)

    def generate_interactions(
        self,
        videos: pd.DataFrame,
        users: pd.DataFrame,
        topic_names: list[str] | None = None,
    ) -> pd.DataFrame:
        topic_names = topic_names or [c.replace("pref_", "") for c in users.columns if c.startswith("pref_")]
        topic_names = topic_names or sorted(videos["topic"].astype(str).unique().tolist())
        topic_idx = {topic: i for i, topic in enumerate(topic_names)}
        topic_video_idx = {topic: videos[videos["topic"] == topic].index.tolist() for topic in topic_names}
        channel_video_idx = {channel: grp.index.tolist() for channel, grp in videos.groupby("channel_name")}
        other_topics = {topic: [candidate for candidate in topic_names if candidate != topic] for topic in topic_names}
        vid_topic = videos["topic"].to_numpy()
        vid_topic_idx = np.array([topic_idx[t] for t in vid_topic], dtype=np.int32)
        vid_channel = videos["channel_name"].to_numpy()
        vid_ids = videos["video_id"].to_numpy()
        vid_quality = videos["quality_score"].to_numpy()
        vid_pop = videos["pop_score"].to_numpy()
        vid_avd = videos["avd_fraction"].to_numpy()
        vid_ctr_logit = videos["ctr_logit"].to_numpy()
        vid_ent = videos["entertainment_score"].to_numpy()
        vid_publish_dates = pd.to_datetime(videos["publish_date"]).to_numpy().astype("datetime64[D]")
        vid_concepts = [self._parse_concepts(c) for c in videos["concepts"].to_numpy()]
        pref_cols = [f"pref_{t}" for t in topic_names]
        interactions = []

        for user in users.to_dict("records"):
            user_pref = np.array([user[col] for col in pref_cols], dtype=float)
            user_pref = user_pref / user_pref.sum()
            user_concepts = self._parse_concepts(user.get("user_concepts", "none"))
            mults = USER_TYPE_SCORE_MULTS[user["user_type"]]
            seen_ever: set[int] = set()
            session_days = sorted(
                self.rng.integers(0, self.config.days_window, size=int(user["avg_sessions"])).tolist()
            )
            for sess_idx, day_offset in enumerate(session_days):
                sess_date = self._session_datetime(day_offset)
                session_topic = (
                    None
                    if self.rng.random() < float(user["explore_rate"])
                    else topic_names[int(self.rng.choice(len(topic_names), p=user_pref))]
                )
                watched_session: set[int] = set()
                last_channel = None
                minute_cursor = 0
                sess_len = min(
                    max(1, int(self.rng.lognormal(np.log(float(user["avg_session_len"])), 0.4))),
                    30,
                )
                for _ in range(sess_len):
                    step_topic, session_topic = self._step_topic(user_pref, session_topic, topic_names)
                    cands = self._candidate_indices(step_topic, topic_video_idx, other_topics, channel_video_idx, last_channel, watched_session, seen_ever, vid_topic)
                    if not cands:
                        continue
                    cands_np = np.array(cands, dtype=int)
                    age = (np.datetime64(sess_date.date(), "D") - vid_publish_dates[cands_np]).astype(int)
                    mask = age >= 0
                    if not mask.any():
                        continue
                    cands_np = cands_np[mask]
                    age = age[mask]
                    scores = self._score_candidates(cands_np, age, step_topic, user_pref, float(user["entertainment_pref"]), user_concepts, vid_concepts, last_channel, mults, vid_topic, vid_topic_idx, vid_channel, vid_ctr_logit, vid_ent, vid_quality, vid_pop)
                    probs = self._softmax(scores)
                    chosen_local = int(self.rng.choice(len(cands_np), p=probs))
                    chosen_idx = int(cands_np[chosen_local])
                    neg_ids = self._negative_ids(cands_np, scores, chosen_local, vid_ids)
                    watch_fraction, liked = self._engagement(chosen_idx, user_pref, float(user["entertainment_pref"]), user_concepts, vid_concepts, vid_topic_idx, vid_ent, vid_avd)
                    minute_cursor += int(self.rng.integers(3, 18))
                    interactions.append(
                        {
                            "user_id": user["user_id"],
                            "video_id": str(vid_ids[chosen_idx]),
                            "session_id": f"{user['user_id']}_s{sess_idx}",
                            "timestamp": (sess_date + timedelta(minutes=minute_cursor)).strftime("%Y-%m-%d %H:%M:%S"),
                            "watch_fraction": round(watch_fraction, 3),
                            "liked": liked,
                            "neg_video_ids": neg_ids,
                            "candidate_pool_size": len(cands_np),
                        }
                    )
                    watched_session.add(chosen_idx)
                    seen_ever.add(chosen_idx)
                    last_channel = vid_channel[chosen_idx]
        return pd.DataFrame(interactions)

    def _sample_age_at_start(self) -> int:
        tier = self.rng.random()
        if tier < 0.60:
            return int(self.rng.integers(91, 731))
        if tier < 0.85:
            return int(self.rng.integers(14, 91))
        return int(self.rng.integers(-(self.config.days_window - 5), 14))

    def _title(self, topic: str) -> str:
        title = random.choice(TITLE_TEMPLATES[topic])
        for key, options in FILL_WORDS.items():
            token = "{" + key + "}"
            if token in title:
                title = title.replace(token, random.choice(options), 1)
        return title

    def _video_concepts(self, topic: str) -> str:
        if self.rng.random() > 0.30:
            return "none"
        pool = TOPIC_CONCEPTS.get(topic, [])
        chosen = self.rng.choice(pool, size=1 if self.rng.random() < 0.75 else 2, replace=False)
        return "|".join(chosen.tolist())

    def _user_concepts(self, primary: str, secondary: str | None) -> str:
        if self.rng.random() > 0.35:
            return "none"
        pools = [self._concept_pool(primary)]
        if secondary:
            pools.append(self._concept_pool(secondary))
        pools = [pool for pool in pools if pool]
        if not pools:
            return "none"
        chosen = {
            str(self.rng.choice(random.choice(pools)))
            for _ in range(int(self.rng.choice([1, 2, 3], p=[0.55, 0.30, 0.15])))
        }
        return "|".join(sorted(chosen)) if chosen else "none"

    def _candidate_indices(self, step_topic, topic_video_idx, other_topics, channel_video_idx, last_channel, watched_session, seen_ever, vid_topic) -> list[int]:
        primary_pool = topic_video_idx.get(step_topic, [])
        if not primary_pool:
            return []
        main = self.rng.choice(primary_pool, size=min(35, len(primary_pool)), replace=False).tolist()
        cross = []
        if other_topics[step_topic]:
            cross = [
                int(self.rng.choice(topic_video_idx[t]))
                for t in self.rng.choice(other_topics[step_topic], size=8, replace=True)
                if topic_video_idx[t]
            ]
        channel = []
        if last_channel is not None:
            pool = [idx for idx in channel_video_idx.get(last_channel, []) if idx not in watched_session]
            channel = self.rng.choice(pool, size=min(3, len(pool)), replace=False).tolist() if pool else []
        eligible = []
        for idx in set(main + cross + channel) - watched_session:
            if idx not in seen_ever or self.rng.random() < REWATCH_PROB.get(str(vid_topic[idx]), 0.04):
                eligible.append(int(idx))
        return eligible

    def _score_candidates(self, cands, age, step_topic, user_pref, ent_pref, user_concepts, vid_concepts, last_channel, mults, vid_topic, vid_topic_idx, vid_channel, vid_ctr_logit, vid_ent, vid_quality, vid_pop):
        m_topic, m_ctr, m_ent, m_quality, m_pop, m_recency, m_momentum = mults
        personalization = user_pref[vid_topic_idx[cands]] + 0.5 * (vid_topic[cands] == step_topic).astype(float)
        dynamic_recency = np.exp(-np.log(2) * age / self.config.recency_half_life)
        growth = 1.0 - np.exp(-np.log(2) * age / self.config.popularity_growth_half_life)
        concept_match = np.array([len(user_concepts & vid_concepts[c]) / max(len(user_concepts), 1) for c in cands]) if user_concepts else np.zeros(len(cands))
        channel_boost = (vid_channel[cands] == last_channel).astype(float) if last_channel is not None else np.zeros(len(cands))
        return (
            m_topic * 2.2 * personalization
            + m_ctr * 0.5 * vid_ctr_logit[cands]
            + m_ent * 0.6 * (1.0 - np.abs(vid_ent[cands] - ent_pref))
            + 0.35 * concept_match
            + m_quality * 0.4 * vid_quality[cands]
            + m_pop * 0.4 * vid_pop[cands] * growth
            + m_recency * 0.3 * dynamic_recency
            + m_momentum * 0.60 * channel_boost
            + self.rng.normal(0, 0.25, size=len(cands))
        )

    def _engagement(self, chosen_idx, user_pref, ent_pref, user_concepts, vid_concepts, vid_topic_idx, vid_ent, vid_avd) -> tuple[float, int]:
        pref_strength = float(user_pref[int(vid_topic_idx[chosen_idx])])
        concept_match = len(user_concepts & vid_concepts[chosen_idx]) / max(len(user_concepts), 1) if user_concepts else 0.0
        lift = 0.12 * pref_strength + 0.08 * (1.0 - abs(float(vid_ent[chosen_idx]) - ent_pref)) + 0.05 * concept_match - 0.05 * (1.0 - pref_strength)
        watch_fraction = float(np.clip(float(vid_avd[chosen_idx]) + lift + self.rng.normal(0, 0.08), 0.02, 1.0))
        like_score = 0.70 * (watch_fraction - 0.80) + 0.30 * float(self.rng.normal(0.0, 0.20))
        like_prob = 1.0 / (1.0 + np.exp(-7.0 * like_score))
        return watch_fraction, int(self.rng.random() < like_prob)

    def _step_topic(
        self,
        user_pref,
        session_topic: str | None,
        topic_names: list[str] | None = None,
    ) -> tuple[str, str | None]:
        topic_names = topic_names or TOPIC_NAMES
        if session_topic and self.rng.random() < self.config.session_topic_stay:
            return session_topic, session_topic
        idx = int(self.rng.choice(len(topic_names), p=user_pref))
        return topic_names[idx], topic_names[idx]

    def _negative_ids(self, cands, scores, chosen_local, vid_ids) -> str:
        bottom = np.argsort(scores)[: len(cands) // 2]
        bottom = bottom[bottom != chosen_local]
        if len(bottom) > self.config.n_negatives:
            bottom = self.rng.choice(bottom, size=self.config.n_negatives, replace=False)
        return "|".join(map(str, vid_ids[cands[bottom]].tolist())) if len(bottom) else "none"

    def _session_datetime(self, day_offset: int):
        hour = int(np.clip(self.rng.normal(21, 2), 17, 23)) if self.rng.random() < 0.65 else int(np.clip(self.rng.normal(15, 3), 7, 17))
        return self.config.start_date + timedelta(days=int(day_offset), hours=hour, minutes=int(self.rng.integers(0, 60)))

    def _dirichlet_alpha(
        self,
        user_type: str,
        primary: str,
        secondary: str | None,
        topic_names: list[str] | None = None,
    ):
        topic_names = topic_names or TOPIC_NAMES
        alpha = np.ones(len(topic_names)) * 0.5
        if user_type == "specialist":
            alpha[topic_names.index(primary)] = 10.0
        elif user_type == "generalist":
            alpha[topic_names.index(primary)] = 4.0
            if secondary:
                alpha[topic_names.index(secondary)] = 2.5
        else:
            alpha = np.ones(len(topic_names)) * 1.5
        return alpha

    def _shifted_beta(self, params: tuple[float, float], shift: float) -> float:
        a, b = params
        concentration = a + b
        mean = float(np.clip(a / concentration + shift, 0.05, 0.95))
        return float(self.rng.beta(mean * concentration, (1 - mean) * concentration))

    @staticmethod
    def _watcher_type(avg_sessions: int, avg_session_len: int) -> str:
        score = avg_sessions + avg_session_len * 0.8
        return "light" if score < 12 else "medium" if score < 22 else "heavy"

    @staticmethod
    def _softmax(scores, temp: float = 0.8):
        scores = scores / max(temp, 1e-8)
        scores = scores - np.max(scores)
        exp = np.exp(scores)
        return exp / (np.sum(exp) + 1e-9)

    @staticmethod
    def _logit(p: float, eps: float = 1e-6) -> float:
        p = np.clip(p, eps, 1 - eps)
        return float(np.log(p / (1 - p)))

    @staticmethod
    def _parse_concepts(raw: str) -> set[str]:
        if pd.isna(raw) or raw in {"", "none"}:
            return set()
        return set(str(raw).split("|"))

    @staticmethod
    def _concept_pool(topic: str) -> list[str]:
        fallback = [token.lower().replace("-", "_") for token in str(topic).split() if token]
        return TOPIC_CONCEPTS.get(topic, fallback)

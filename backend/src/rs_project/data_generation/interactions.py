"""Generate synthetic user-video session interactions."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from rs_project.data_generation.constants import (
    CHANNEL_MOMENTUM_WEIGHT,
    CTR_WEIGHT,
    DAYS_WINDOW,
    ENTERTAINMENT_WEIGHT,
    N_NEGATIVES,
    NOISE_LEVEL,
    POP_GROWTH_HALF_LIFE,
    POPULARITY_WEIGHT,
    QUALITY_WEIGHT,
    RECENCY_HALF_LIFE,
    RECENCY_WEIGHT,
    REWATCH_PROB,
    REWATCH_PROB_DEFAULT,
    SESSION_TOPIC_STAY,
    START_DATE,
    TOPIC_MATCH_WEIGHT,
    TOPIC_NAMES,
    USER_TYPE_SCORE_MULTS,
)
from rs_project.data_generation.videos import logit


def softmax(scores: np.ndarray, temp: float = 0.8) -> np.ndarray:
    """
    Purpose: Convert raw numeric scores into a probability distribution.
    Inputs: `scores: np.ndarray`, `temp: float`.
    Outputs: `np.ndarray` value produced by the workflow.
    """
    scaled = scores / max(temp, 1e-8)
    scaled = scaled - np.max(scaled)
    exp_scores = np.exp(scaled)
    return exp_scores / (np.sum(exp_scores) + 1e-9)


def _ensure_generator_columns(videos_df: pd.DataFrame) -> pd.DataFrame:
    """
    Purpose: Fill missing generator columns required for synthetic interaction scoring.
    Inputs: `videos_df: pd.DataFrame`.
    Outputs: `pd.DataFrame` value produced by the workflow.
    """
    df = videos_df.copy()

    if "ctr" not in df:
        df["ctr"] = df.get("click_score", pd.Series(0.06, index=df.index)).astype(float)
    if "avd_fraction" not in df:
        df["avd_fraction"] = df.get("watch_score", pd.Series(0.55, index=df.index)).astype(float)
    if "duration_sec" not in df:
        df["duration_sec"] = 600
    if "avd_sec" not in df:
        df["avd_sec"] = (
            (df["avd_fraction"].astype(float) * df["duration_sec"].astype(float))
            .round()
            .astype(int)
        )
    if "entertainment_score" not in df:
        df["entertainment_score"] = np.clip(
            0.5 * df["ctr"].astype(float) / 0.15 + 0.5 * df["avd_fraction"].astype(float),
            0.0,
            1.0,
        )
    if "publish_date" not in df:
        days = df.get("upload_days_ago", pd.Series(365, index=df.index)).astype(int)
        df["publish_date"] = [
            (START_DATE - timedelta(days=int(day))).strftime("%Y-%m-%d") for day in days
        ]
    if "quality_score" not in df:
        df["quality_score"] = np.clip(
            0.35 * df["avd_fraction"].astype(float) + 0.15 * df["ctr"].astype(float) / 0.15 + 0.25,
            0.0,
            1.0,
        )
    if "view_count" not in df:
        df["view_count"] = 1
    if "pop_score" not in df:
        df["pop_score"] = df["view_count"].rank(pct=True).round(4)
    if "ctr_logit" not in df:
        df["ctr_logit"] = logit(df["ctr"].astype(float).to_numpy()).round(4)

    return df


def generate_interactions(
    videos_df: pd.DataFrame,
    users_df: pd.DataFrame,
    num_interactions: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Purpose: Generate synthetic watch interactions from user and video tables.
    Inputs: `videos_df: pd.DataFrame`, `users_df: pd.DataFrame`, `num_interactions: int | None`, `seed: int`.
    Outputs: `pd.DataFrame` value produced by the workflow.
    """
    rng = np.random.default_rng(seed)
    videos_table = _ensure_generator_columns(videos_df)
    interactions = _generate_from_tables(videos_table, users_df, rng)
    if num_interactions is not None and len(interactions) > num_interactions:
        interactions = _sample_whole_sessions(interactions, num_interactions, seed)
    return interactions.reset_index(drop=True)


def _sample_whole_sessions(df: pd.DataFrame, target_rows: int, seed: int) -> pd.DataFrame:
    """
    Purpose: Sample complete session lengths and topic paths for synthetic behavior.
    Inputs: `df: pd.DataFrame`, `target_rows: int`, `seed: int`.
    Outputs: `pd.DataFrame` value produced by the workflow.
    """
    if target_rows <= 0:
        return df.head(0)

    group_cols = ["user_id", "session_id"]
    sizes = df.groupby(group_cols, sort=False).size().reset_index(name="_rows")
    rng = np.random.default_rng(seed)
    sizes = sizes.iloc[rng.permutation(len(sizes))].reset_index(drop=True)
    sizes["_cum_rows"] = sizes["_rows"].cumsum()
    keep = sizes[sizes["_cum_rows"] <= target_rows]
    if keep.empty:
        keep = sizes.head(1)

    keep_keys = pd.MultiIndex.from_frame(keep[group_cols])
    row_keys = pd.MultiIndex.from_frame(df[group_cols])
    return df.loc[row_keys.isin(keep_keys)].sort_index()


def _generate_from_tables(
    videos_df: pd.DataFrame,
    users_df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Purpose: Create interaction rows from prepared user and video tables.
    Inputs: `videos_df: pd.DataFrame`, `users_df: pd.DataFrame`, `rng: np.random.Generator`.
    Outputs: `pd.DataFrame` value produced by the workflow.
    """
    topic_video_idx = {
        topic: videos_df[videos_df["topic"] == topic].index.tolist() for topic in TOPIC_NAMES
    }
    channel_video_idx = {
        channel: group.index.tolist() for channel, group in videos_df.groupby("channel_name")
    }

    vid_quality = videos_df["quality_score"].astype(float).to_numpy()
    vid_pop = videos_df["pop_score"].astype(float).to_numpy()
    vid_topic = videos_df["topic"].to_numpy()
    vid_channel = videos_df["channel_name"].to_numpy()
    vid_avd = videos_df["avd_fraction"].astype(float).to_numpy()
    vid_ids = videos_df["video_id"].to_numpy()
    vid_ctr_logit = videos_df["ctr_logit"].astype(float).to_numpy()
    vid_ent = videos_df["entertainment_score"].astype(float).to_numpy()
    vid_duration = videos_df["duration_sec"].astype(float).to_numpy()
    vid_publish_dates = pd.to_datetime(videos_df["publish_date"]).values.astype("datetime64[D]")

    topic_to_idx = {topic: idx for idx, topic in enumerate(TOPIC_NAMES)}
    unknown_topics = sorted(set(vid_topic) - set(TOPIC_NAMES))
    if unknown_topics:
        raise ValueError(
            "Video topics are not configured in TOPIC_NAMES: " + ", ".join(map(str, unknown_topics))
        )
    vid_topic_idx = np.array([topic_to_idx[topic] for topic in vid_topic], dtype=np.int32)
    other_topics = {
        topic: [other for other in TOPIC_NAMES if other != topic] for topic in TOPIC_NAMES
    }

    pref_cols = [f"pref_{topic}" for topic in TOPIC_NAMES]
    interactions = []

    for user, pref_values in zip(
        users_df.itertuples(index=False),
        users_df[pref_cols].to_numpy(dtype=float),
        strict=True,
    ):
        user_id = int(user.user_id)
        explore = float(user.explore_rate)
        n_sessions = int(user.avg_sessions)
        base_len = int(user.avg_session_len)
        ent_pref = float(user.entertainment_pref)
        user_type = str(user.user_type)

        pref_vec = np.array(pref_values, dtype=float)
        pref_vec /= pref_vec.sum()

        m_topic, m_ctr, m_ent, m_quality, m_pop, m_recency, m_momentum = USER_TYPE_SCORE_MULTS[
            user_type
        ]

        session_days = sorted(rng.integers(0, DAYS_WINDOW, size=n_sessions).tolist())
        seen_ever: set[int] = set()

        for sess_idx, day_offset in enumerate(session_days):
            if rng.random() < 0.65:
                start_hour = int(np.clip(rng.normal(21, 2), 17, 23))
            else:
                start_hour = int(np.clip(rng.normal(15, 3), 7, 17))

            sess_date = START_DATE + timedelta(
                days=int(day_offset),
                hours=start_hour,
                minutes=int(rng.integers(0, 60)),
            )
            sess_date_np = np.datetime64(sess_date.date(), "D")
            sess_len = min(max(1, int(rng.lognormal(np.log(base_len), 0.4))), 30)
            sess_id = f"{user_id}_s{sess_idx}"
            is_explore = rng.random() < explore
            minute_cursor = 0
            event_step = 0
            last_channel: str | None = None
            watched_session: set[int] = set()
            session_topic = (
                TOPIC_NAMES[int(rng.choice(len(TOPIC_NAMES), p=pref_vec))]
                if not is_explore
                else None
            )

            for _ in range(sess_len):
                if is_explore:
                    blend = 0.3 * pref_vec + 0.7 * np.ones(len(TOPIC_NAMES)) / len(TOPIC_NAMES)
                    blend /= blend.sum()
                    step_topic = TOPIC_NAMES[int(rng.choice(len(TOPIC_NAMES), p=blend))]
                elif rng.random() < SESSION_TOPIC_STAY:
                    step_topic = str(session_topic)
                else:
                    perturb = rng.dirichlet(np.ones(len(TOPIC_NAMES)) * 0.3)
                    blend = 0.9 * pref_vec + 0.1 * perturb
                    blend /= blend.sum()
                    step_topic = TOPIC_NAMES[int(rng.choice(len(TOPIC_NAMES), p=blend))]
                    session_topic = step_topic

                primary_pool = topic_video_idx.get(step_topic, [])
                if not primary_pool:
                    continue

                main_cands = rng.choice(
                    primary_pool,
                    size=min(35, len(primary_pool)),
                    replace=False,
                ).tolist()
                cross_cands = []
                for _ in range(8):
                    other_topic = str(rng.choice(other_topics[step_topic]))
                    pool = topic_video_idx.get(other_topic, [])
                    if pool:
                        cross_cands.append(int(rng.choice(pool)))

                channel_cands = []
                if last_channel:
                    channel_pool = [
                        idx
                        for idx in channel_video_idx.get(last_channel, [])
                        if idx not in watched_session
                    ]
                    if channel_pool:
                        channel_cands = rng.choice(
                            channel_pool,
                            size=min(3, len(channel_pool)),
                            replace=False,
                        ).tolist()

                raw_cands = list(set(main_cands + cross_cands + channel_cands) - watched_session)
                eligible = []
                for idx in raw_cands:
                    if idx in seen_ever:
                        rewatch_prob = REWATCH_PROB.get(str(vid_topic[idx]), REWATCH_PROB_DEFAULT)
                        if rng.random() < rewatch_prob:
                            eligible.append(idx)
                    else:
                        eligible.append(idx)
                if not eligible:
                    continue

                cands = np.array(eligible, dtype=int)
                dynamic_age = (sess_date_np - vid_publish_dates[cands]).astype(int)
                published_mask = dynamic_age >= 0
                if not published_mask.any():
                    continue

                cands = cands[published_mask]
                dynamic_age = dynamic_age[published_mask]
                dynamic_recency = np.exp(-np.log(2) * dynamic_age / RECENCY_HALF_LIFE)
                pop_growth = 1.0 - np.exp(-np.log(2) * dynamic_age / POP_GROWTH_HALF_LIFE)
                dynamic_pop = vid_pop[cands] * pop_growth

                cand_topic_idx = vid_topic_idx[cands]
                personalization = pref_vec[cand_topic_idx] + 0.5 * (
                    vid_topic[cands] == step_topic
                ).astype(float)
                ent_match = 1.0 - np.abs(vid_ent[cands] - ent_pref)
                channel_boost = (
                    (vid_channel[cands] == last_channel).astype(float)
                    if last_channel
                    else np.zeros(len(cands))
                )
                noise = rng.normal(0, NOISE_LEVEL, size=len(cands))

                score = (
                    m_topic * TOPIC_MATCH_WEIGHT * personalization
                    + m_ctr * CTR_WEIGHT * vid_ctr_logit[cands]
                    + m_ent * ENTERTAINMENT_WEIGHT * ent_match
                    + m_quality * QUALITY_WEIGHT * vid_quality[cands]
                    + m_pop * POPULARITY_WEIGHT * dynamic_pop
                    + m_recency * RECENCY_WEIGHT * dynamic_recency
                    + m_momentum * CHANNEL_MOMENTUM_WEIGHT * channel_boost
                    + noise
                )

                probs = softmax(score)
                chosen_pos = int(rng.choice(len(cands), p=probs))
                chosen_idx = int(cands[chosen_pos])

                sorted_pos = np.argsort(score)
                bottom_half = [
                    pos for pos in sorted_pos[: len(sorted_pos) // 2] if pos != chosen_pos
                ]
                n_neg = min(N_NEGATIVES, len(bottom_half))
                neg_video_ids = (
                    "|".join(
                        str(int(vid_ids[cands[pos]]))
                        for pos in rng.choice(bottom_half, size=n_neg, replace=False)
                    )
                    if n_neg > 0
                    else "none"
                )

                chosen_topic_idx = int(vid_topic_idx[chosen_idx])
                pref_strength = float(pref_vec[chosen_topic_idx])
                ent_match_chosen = 1.0 - abs(float(vid_ent[chosen_idx]) - ent_pref)
                lift = (
                    0.12 * pref_strength
                    + 0.08 * ent_match_chosen
                    - 0.05 * (1.0 - pref_strength)
                )
                watch_fraction = float(
                    np.clip(
                        float(vid_avd[chosen_idx]) + lift + rng.normal(0, 0.08),
                        0.02,
                        1.0,
                    )
                )
                satisfaction = float(rng.normal(0.0, 0.20))
                like_score = 0.70 * (watch_fraction - 0.80) + 0.30 * satisfaction
                like_prob = 1.0 / (1.0 + np.exp(-7.0 * like_score))
                liked = int(rng.random() < like_prob)

                timestamp = sess_date + timedelta(minutes=minute_cursor)
                minute_cursor += max(
                    1,
                    int(vid_duration[chosen_idx] * watch_fraction / 60),
                ) + int(rng.integers(1, 4))

                interactions.append(
                    {
                        "user_id": user_id,
                        "video_id": int(vid_ids[chosen_idx]),
                        "session_id": sess_id,
                        "step": event_step,
                        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                        "watch_fraction": round(watch_fraction, 3),
                        "liked": liked,
                        "neg_video_ids": neg_video_ids,
                        "candidate_pool_size": len(cands),
                    }
                )

                watched_session.add(chosen_idx)
                seen_ever.add(chosen_idx)
                last_channel = str(vid_channel[chosen_idx])
                event_step += 1

    return pd.DataFrame(interactions)

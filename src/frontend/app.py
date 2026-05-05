from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rs_project.config.settings import get_settings  # noqa: E402
from rs_project.ml.models.two_stage import TwoStageRecommender  # noqa: E402


st.set_page_config(page_title="MiniTube RS", page_icon="▶", layout="wide")

settings = get_settings()


@st.cache_data
def load_data(data_dir: str):
    data_path = Path(data_dir)
    return (
        pd.read_csv(data_path / "videos.csv"),
        pd.read_csv(data_path / "users.csv"),
        pd.read_csv(data_path / "interactions.csv"),
    )


@st.cache_resource
def load_model(model_path: str):
    return TwoStageRecommender.load(Path(model_path))


st.title("MiniTube")

if not settings.model_path.exists():
    st.warning("No trained model found. Run `python scripts/train_model.py` after generating data.")
    st.stop()

videos, users, interactions = load_data(str(settings.data_dir))
model = load_model(str(settings.model_path))

left, right = st.columns([0.28, 0.72])

with left:
    user_id = st.selectbox("User", users["user_id"].head(500).tolist())
    k = st.slider("Recommendations", 6, 24, 12)
    user = users[users["user_id"] == user_id].iloc[0]
    st.metric("User type", user["user_type"])
    st.metric("Primary topic", user["primary_topic"])
    st.metric("Entertainment pref", f"{user['entertainment_pref']:.2f}")
    st.caption("Recent watch history")
    recent = interactions[interactions["user_id"] == user_id].sort_values("timestamp").tail(8)
    recent = recent.merge(videos[["video_id", "title", "topic"]], on="video_id", how="left")
    st.dataframe(recent[["timestamp", "title", "topic", "watch_fraction", "liked"]], hide_index=True, use_container_width=True)

with right:
    recs = model.recommend(user_id, k=k)
    rec_df = pd.DataFrame([rec.__dict__ for rec in recs]).merge(videos, on="video_id", how="left")
    st.subheader("Recommended next")
    for _, row in rec_df.iterrows():
        with st.container(border=True):
            top, meta = st.columns([0.72, 0.28])
            with top:
                st.markdown(f"### {row['title']}")
                st.caption(f"{row['channel_name']} · {row['topic']} · concepts: {row['concepts']}")
                st.write(row["reason"])
            with meta:
                if row.get("thumbnail_url"):
                    st.image(row["thumbnail_url"], use_container_width=True)
                st.metric("Score", f"{row['score']:.3f}")
                st.progress(float(min(max(row["click_score"], 0), 1)), text=f"Click {row['click_score']:.2f}")
                st.progress(float(min(max(row["watch_score"], 0), 1)), text=f"Watch {row['watch_score']:.2f}")
                st.progress(float(min(max(row["like_score"], 0), 1)), text=f"Like {row['like_score']:.2f}")

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize
from torch import nn
from torch.utils.data import DataLoader

from rs_project.ml.features.build_features import minmax, parse_concepts, recency_score, video_text
from rs_project.ml.models.contracts import (
    FORBIDDEN_VIDEO_COLUMNS,
    REQUIRED_INTERACTION_COLUMNS,
    REQUIRED_USER_COLUMNS,
    REQUIRED_VIDEO_COLUMNS,
    infer_topic_names,
)
from rs_project.ml.models.datasets import PairDataset
from rs_project.ml.models.recommendation import Recommendation
from rs_project.ml.models.towers import CrossNetwork, MTLDCNRanker, UserTransformerTower


class TwoStageRecommender:
    """SOTA-inspired YouTube-style recommender.

    Retrieval:
      1. Transfer-learning item text embeddings when a local SentenceTransformer is available.
         Falls back to TF-IDF + SVD so the project remains runnable offline.
      2. SASRec-style Transformer user tower over the last watched videos.
      3. Matrix factorization signal blended with the neural retrieval score.

    Ranking:
      Multi-task DCN ranker predicting click probability, like probability, and watch fraction.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        max_seq_len: int = 10,
        random_state: int = 42,
        retrieval_epochs: int = 2,
        ranking_epochs: int = 3,
        batch_size: int = 512,
        max_train_pairs: int = 180_000,
        max_negatives_per_positive: int = 6,
        use_bert_if_available: bool = True,
    ):
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        self.random_state = random_state
        self.retrieval_epochs = retrieval_epochs
        self.ranking_epochs = ranking_epochs
        self.batch_size = batch_size
        self.max_train_pairs = max_train_pairs
        self.max_negatives_per_positive = max_negatives_per_positive
        self.use_bert_if_available = use_bert_if_available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.text_embedding_source = "untrained"
        self.ann_backend = "unbuilt"
        self.topic_names: list[str] = []

    def fit(
        self,
        videos: pd.DataFrame,
        users: pd.DataFrame,
        interactions: pd.DataFrame,
    ) -> dict[str, float]:
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        self.topic_names = infer_topic_names(videos, users)
        self._validate_training_inputs(videos, users, interactions)
        self.videos = videos.reset_index(drop=True).copy()
        self.users = users.reset_index(drop=True).copy()
        self.interactions = interactions.copy()
        self.interactions["timestamp"] = pd.to_datetime(self.interactions["timestamp"])
        self.video_index = {
            video_id: idx for idx, video_id in enumerate(self.videos["video_id"].astype(str))
        }
        self.user_index = {
            user_id: idx for idx, user_id in enumerate(self.users["user_id"].astype(str))
        }
        self.user_rows = {
            str(row["user_id"]): row for row in self.users.to_dict("records")
        }
        self.video_concepts = [parse_concepts(c) for c in self.videos["concepts"]]

        item_vectors = self._fit_item_text_embeddings()
        self._fit_matrix_factorization()
        self._fit_static_feature_arrays()
        self.user_tower = UserTransformerTower(
            num_items=len(self.videos),
            embedding_dim=self.embedding_dim,
            max_seq_len=self.max_seq_len,
            item_initializers=item_vectors,
        ).to(self.device)

        retrieval_dataset = self._build_pair_dataset(include_dense=False)
        self._train_retrieval_tower(retrieval_dataset)
        self._refresh_neural_item_vectors()
        self._build_ann_index()

        dense_dim = len(self._dense_feature_names())
        self.ranker = MTLDCNRanker(self.embedding_dim, dense_dim).to(self.device)
        ranking_dataset = self._build_pair_dataset(include_dense=True)
        self._train_ranker(ranking_dataset)
        metrics = self._evaluate_sample(ranking_dataset)
        metrics["text_embedding_source"] = self.text_embedding_source
        metrics["ann_backend"] = self.ann_backend
        metrics["retrieval_train_pairs"] = float(len(retrieval_dataset))
        metrics["ranking_train_pairs"] = float(len(ranking_dataset))
        metrics["trainable_parameters"] = float(self._count_trainable_parameters())
        self.to_cpu()
        return metrics

    def recommend(
        self,
        user_id: str,
        k: int = 12,
        candidate_k: int = 180,
        exclude_seen: bool = True,
    ) -> list[Recommendation]:
        if user_id not in self.user_index:
            raise KeyError(f"Unknown user_id: {user_id}")
        sequence = self._current_sequence(user_id)
        exclude_video_ids = set()
        if exclude_seen:
            exclude_video_ids = set(
                self.interactions.loc[self.interactions["user_id"] == user_id, "video_id"].astype(str)
            )
        return self._recommend_from_sequence(
            user_id=user_id,
            sequence=sequence,
            timestamp=pd.Timestamp.now(),
            k=k,
            candidate_k=candidate_k,
            exclude_video_ids=exclude_video_ids,
        )

    def recommend_for_history(
        self,
        user_id: str,
        history_video_ids: Sequence[str],
        timestamp: pd.Timestamp | None = None,
        k: int = 12,
        candidate_k: int = 180,
        exclude_history: bool = True,
    ) -> list[Recommendation]:
        """Recommend from an explicit history prefix.

        This is useful for temporal evaluation: give the model only the user's history
        before a held-out event and see whether it recommends the next watched video.
        """
        if user_id not in self.user_index:
            raise KeyError(f"Unknown user_id: {user_id}")
        sequence = self._sequence_from_video_ids(history_video_ids)
        exclude_video_ids = set(map(str, history_video_ids)) if exclude_history else set()
        return self._recommend_from_sequence(
            user_id=user_id,
            sequence=sequence,
            timestamp=pd.Timestamp(timestamp) if timestamp is not None else pd.Timestamp.now(),
            k=k,
            candidate_k=candidate_k,
            exclude_video_ids=exclude_video_ids,
        )

    def _recommend_from_sequence(
        self,
        user_id: str,
        sequence: np.ndarray,
        timestamp: pd.Timestamp,
        k: int,
        candidate_k: int,
        exclude_video_ids: set[str],
    ) -> list[Recommendation]:
        timestamp = pd.Timestamp(timestamp)
        candidates, retrieval_scores = self._retrieve_from_sequence(
            user_id=user_id,
            sequence=sequence,
            timestamp=timestamp,
            candidate_k=candidate_k,
            exclude_video_ids=exclude_video_ids,
        )
        if len(candidates) == 0:
            return []

        dense = np.vstack(
            [
                self._dense_features(user_id, int(item_idx), timestamp, len(candidates))
                for item_idx in candidates
            ]
        )
        self.user_tower.eval()
        self.ranker.eval()
        with torch.no_grad():
            seq = torch.as_tensor(
                np.repeat(sequence[None, :], len(candidates), axis=0),
                dtype=torch.long,
                device=self.device,
            )
            item_ids = torch.as_tensor(candidates + 1, dtype=torch.long, device=self.device)
            dense_t = torch.as_tensor(dense, dtype=torch.float32, device=self.device)
            user_vec = self.user_tower(seq)
            item_vec = self.user_tower.item_embedding(item_ids)
            item_vec = nn.functional.normalize(item_vec, dim=-1)
            click_logit, like_logit, watch_logit = self.ranker(user_vec, item_vec, dense_t)
            click = torch.sigmoid(click_logit).cpu().numpy()
            like = torch.sigmoid(like_logit).cpu().numpy()
            watch = torch.sigmoid(watch_logit).cpu().numpy()

        utility = (
            1.00 * click
            + 0.35 * like
            + 0.55 * watch
            + 0.12 * minmax(retrieval_scores)
            + 0.05 * dense[:, self._dense_feature_names().index("diversity_bonus")]
        )
        order = np.argsort(-utility)[:k]
        results = []
        for pos in order:
            video_row = self.videos.iloc[int(candidates[pos])]
            results.append(
                Recommendation(
                    video_id=str(video_row["video_id"]),
                    score=float(utility[pos]),
                    click_score=float(click[pos]),
                    like_score=float(like[pos]),
                    watch_score=float(watch[pos]),
                    reason=self._reason(user_id, int(candidates[pos]), dense[pos], retrieval_scores[pos]),
                )
            )
        return results

    def retrieve(
        self,
        user_id: str,
        candidate_k: int = 180,
        exclude_seen: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        if user_id not in self.user_index:
            raise KeyError(f"Unknown user_id: {user_id}")
        exclude_video_ids = set()
        if exclude_seen:
            exclude_video_ids = set(
                self.interactions.loc[self.interactions["user_id"] == user_id, "video_id"].astype(str)
            )
        return self._retrieve_from_sequence(
            user_id=user_id,
            sequence=self._current_sequence(user_id),
            timestamp=pd.Timestamp.now(),
            candidate_k=candidate_k,
            exclude_video_ids=exclude_video_ids,
        )

    def _retrieve_from_sequence(
        self,
        user_id: str,
        sequence: np.ndarray,
        timestamp: pd.Timestamp,
        candidate_k: int,
        exclude_video_ids: set[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        self.user_tower.eval()
        with torch.no_grad():
            seq = torch.as_tensor(sequence[None, :], dtype=torch.long, device=self.device)
            user_vec = self.user_tower(seq).cpu().numpy()[0].astype(np.float32)
        neural_scores = self.neural_item_vectors @ user_vec
        mf_scores = self.item_factors @ self.user_factors[self.user_index[user_id]]
        candidate_pool = self._ann_candidate_pool(user_vec, mf_scores, candidate_k)
        candidate_pool = self._filter_candidate_pool(
            candidate_pool,
            timestamp,
            exclude_video_ids,
        )
        if len(candidate_pool) == 0:
            return candidate_pool, np.array([], dtype=np.float32)
        dynamic_recency = self._dynamic_recency(candidate_pool, timestamp)
        retrieval = (
            0.58 * minmax(neural_scores[candidate_pool])
            + 0.24 * minmax(mf_scores[candidate_pool])
            + 0.10 * self.video_popularity[candidate_pool]
            + 0.08 * dynamic_recency
        )
        if len(candidate_pool) < min(candidate_k, len(self.videos)):
            fallback_pool = self._ann_candidate_pool(
                user_vec,
                mf_scores,
                candidate_k,
                force_all=True,
            )
            fallback_pool = self._filter_candidate_pool(
                fallback_pool,
                timestamp,
                exclude_video_ids,
            )
            if len(fallback_pool):
                candidate_pool = fallback_pool
                dynamic_recency = self._dynamic_recency(candidate_pool, timestamp)
                retrieval = (
                    0.64 * minmax(neural_scores[candidate_pool])
                    + 0.20 * minmax(mf_scores[candidate_pool])
                    + 0.10 * self.video_popularity[candidate_pool]
                    + 0.06 * dynamic_recency
                )
        order = np.argsort(-retrieval)[:candidate_k]
        return candidate_pool[order], retrieval[order]

    def save(self, path: Path) -> None:
        self.to_cpu()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "TwoStageRecommender":
        model = joblib.load(path)
        model.device = torch.device("cpu")
        model.to_cpu()
        if not hasattr(model, "topic_names"):
            model.topic_names = infer_topic_names(model.videos, model.users)
        if hasattr(model, "videos") and not hasattr(model, "video_publish_timestamps"):
            model._fit_static_feature_arrays()
        if hasattr(model, "neural_item_vectors"):
            model._build_ann_index()
        return model

    def __getstate__(self):
        state = self.__dict__.copy()
        state["ann_index"] = None
        return state

    def to_cpu(self) -> None:
        self.device = torch.device("cpu")
        if hasattr(self, "user_tower"):
            self.user_tower.to(self.device)
            self.user_tower.eval()
            if hasattr(self.user_tower.encoder, "enable_nested_tensor"):
                self.user_tower.encoder.enable_nested_tensor = False
            if hasattr(self.user_tower.encoder, "use_nested_tensor"):
                self.user_tower.encoder.use_nested_tensor = False
        if hasattr(self, "ranker"):
            self.ranker.to(self.device)
            self.ranker.eval()

    def feature_contract(self) -> dict[str, object]:
        topic_names = self.topic_names or (
            infer_topic_names(self.videos, self.users) if hasattr(self, "videos") else []
        )
        return {
            "allowed_video_columns": sorted(REQUIRED_VIDEO_COLUMNS),
            "allowed_user_profile_columns": sorted(
                REQUIRED_USER_COLUMNS | {f"pref_{topic}" for topic in topic_names}
            ),
            "allowed_interaction_columns": sorted(REQUIRED_INTERACTION_COLUMNS),
            "forbidden_video_columns": sorted(FORBIDDEN_VIDEO_COLUMNS),
            "dense_feature_names": self._dense_feature_names(),
            "topic_names": list(topic_names),
            "text_embedding_source": self.text_embedding_source,
            "ann_backend": self.ann_backend,
        }

    def _validate_training_inputs(
        self,
        videos: pd.DataFrame,
        users: pd.DataFrame,
        interactions: pd.DataFrame,
    ) -> None:
        topic_names = getattr(self, "topic_names", infer_topic_names(videos, users))
        missing_video = REQUIRED_VIDEO_COLUMNS - set(videos.columns)
        missing_user = (
            REQUIRED_USER_COLUMNS | {f"pref_{topic}" for topic in topic_names}
        ) - set(users.columns)
        missing_interactions = REQUIRED_INTERACTION_COLUMNS - set(interactions.columns)
        forbidden_video = FORBIDDEN_VIDEO_COLUMNS & set(videos.columns)
        problems = []
        if missing_video:
            problems.append(f"videos missing required columns: {sorted(missing_video)}")
        if missing_user:
            problems.append(f"users missing required columns: {sorted(missing_user)}")
        if missing_interactions:
            problems.append(
                f"interactions missing required columns: {sorted(missing_interactions)}"
            )
        if forbidden_video:
            problems.append(
                "videos contains generator/debug columns that would risk leakage: "
                f"{sorted(forbidden_video)}"
            )
        if problems:
            raise ValueError("; ".join(problems))

    def _build_ann_index(self) -> None:
        vectors = np.ascontiguousarray(self.neural_item_vectors.astype(np.float32))
        self.ann_index = None
        try:
            import faiss

            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            self.ann_index = index
            self.ann_backend = "faiss.IndexFlatIP"
        except Exception:
            self.ann_backend = "numpy-exact"

    def _ann_candidate_pool(
        self,
        user_vec: np.ndarray,
        mf_scores: np.ndarray,
        candidate_k: int,
        force_all: bool = False,
    ) -> np.ndarray:
        n_items = len(self.videos)
        if force_all or n_items <= candidate_k * 4:
            return np.arange(n_items, dtype=np.int64)

        neural_k = min(n_items, max(candidate_k * 4, candidate_k, 100))
        if getattr(self, "ann_index", None) is not None:
            _, neural_idx = self.ann_index.search(
                np.ascontiguousarray(user_vec.reshape(1, -1).astype(np.float32)),
                neural_k,
            )
            neural_top = neural_idx[0]
        else:
            neural_scores = self.neural_item_vectors @ user_vec
            neural_top = np.argpartition(-neural_scores, neural_k - 1)[:neural_k]

        mf_k = min(n_items, max(candidate_k * 2, candidate_k))
        trend_k = min(n_items, max(candidate_k, 50))
        mf_top = np.argpartition(-mf_scores, mf_k - 1)[:mf_k]
        trend_score = 0.60 * self.video_popularity + 0.40 * self.video_recency
        trend_top = np.argpartition(-trend_score, trend_k - 1)[:trend_k]
        return np.unique(np.concatenate([neural_top, mf_top, trend_top])).astype(np.int64)

    def _filter_candidate_pool(
        self,
        candidate_pool: np.ndarray,
        timestamp: pd.Timestamp,
        exclude_video_ids: set[str],
    ) -> np.ndarray:
        if len(candidate_pool) == 0:
            return candidate_pool
        mask = self._published_mask(candidate_pool, timestamp)
        if exclude_video_ids:
            excluded = {
                self.video_index[video_id]
                for video_id in exclude_video_ids
                if video_id in self.video_index
            }
            if excluded:
                mask &= np.array([idx not in excluded for idx in candidate_pool], dtype=bool)
        return candidate_pool[mask]

    def _published_mask(self, item_indices: np.ndarray, timestamp: pd.Timestamp) -> np.ndarray:
        as_of = pd.Timestamp(timestamp)
        if as_of.tzinfo is not None:
            as_of = as_of.tz_convert(None)
        as_of_np = np.datetime64(as_of.normalize().to_datetime64())
        return self.video_publish_timestamps[item_indices] <= as_of_np

    def _dynamic_recency(self, item_indices: np.ndarray, timestamp: pd.Timestamp) -> np.ndarray:
        as_of = pd.Timestamp(timestamp)
        if as_of.tzinfo is not None:
            as_of = as_of.tz_convert(None)
        as_of_np = np.datetime64(as_of.normalize().to_datetime64())
        ages = (as_of_np - self.video_publish_timestamps[item_indices]).astype("timedelta64[D]")
        ages = np.maximum(ages.astype(float), 0.0)
        return np.exp(-np.log(2) * ages / 60.0)

    def _count_trainable_parameters(self) -> int:
        total = 0
        if hasattr(self, "user_tower"):
            total += sum(p.numel() for p in self.user_tower.parameters() if p.requires_grad)
        if hasattr(self, "ranker"):
            total += sum(p.numel() for p in self.ranker.parameters() if p.requires_grad)
        return total

    def _fit_item_text_embeddings(self) -> np.ndarray:
        texts = video_text(self.videos).astype(str).tolist()
        if self.use_bert_if_available:
            try:
                from sentence_transformers import SentenceTransformer

                encoder = SentenceTransformer(
                    "sentence-transformers/all-MiniLM-L6-v2",
                    local_files_only=True,
                    device=str(self.device),
                )
                vectors = encoder.encode(
                    texts,
                    batch_size=64,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
                self.text_embedding_source = "sentence-transformers/all-MiniLM-L6-v2"
                return self._project_or_pad(np.asarray(vectors, dtype=np.float32))
            except Exception as exc:
                self.text_embedding_source = f"tfidf-svd fallback; local BERT unavailable ({type(exc).__name__})"

        tfidf = TfidfVectorizer(max_features=12_000, ngram_range=(1, 2), min_df=1)
        matrix = tfidf.fit_transform(texts)
        n_components = min(self.embedding_dim, max(2, min(matrix.shape) - 1))
        svd = TruncatedSVD(n_components=n_components, random_state=self.random_state)
        vectors = svd.fit_transform(matrix)
        self.text_vectorizer = tfidf
        self.text_svd = svd
        return self._project_or_pad(normalize(vectors).astype(np.float32))

    def _project_or_pad(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape[1] > self.embedding_dim:
            svd = TruncatedSVD(n_components=self.embedding_dim, random_state=self.random_state)
            vectors = svd.fit_transform(vectors)
            self.text_projection = svd
        elif vectors.shape[1] < self.embedding_dim:
            pad = np.zeros((vectors.shape[0], self.embedding_dim - vectors.shape[1]), dtype=np.float32)
            vectors = np.hstack([vectors, pad])
        return normalize(vectors).astype(np.float32)

    def _fit_matrix_factorization(self) -> None:
        rows, cols, vals = [], [], []
        for row in self.interactions.itertuples(index=False):
            video_id = str(row.video_id)
            user_id = str(row.user_id)
            if user_id in self.user_index and video_id in self.video_index:
                rows.append(self.user_index[user_id])
                cols.append(self.video_index[video_id])
                vals.append(1.0 + float(row.watch_fraction) + 0.4 * int(row.liked))
        matrix = csr_matrix((vals, (rows, cols)), shape=(len(self.users), len(self.videos)))
        n_components = min(self.embedding_dim, max(2, min(matrix.shape) - 1))
        self.mf_svd = TruncatedSVD(n_components=n_components, random_state=self.random_state)
        user_factors = self.mf_svd.fit_transform(matrix)
        item_factors = self.mf_svd.components_.T
        self.user_factors = self._project_or_pad(normalize(user_factors).astype(np.float32))
        self.item_factors = self._project_or_pad(normalize(item_factors).astype(np.float32))

    def _fit_static_feature_arrays(self) -> None:
        self.video_popularity = minmax(np.log1p(self.videos["view_count"].to_numpy(dtype=float)))
        self.video_recency = recency_score(self.videos["publish_date"])
        publish_dates = pd.to_datetime(self.videos["publish_date"], utc=True).dt.tz_convert(None)
        self.video_publish_timestamps = publish_dates.dt.normalize().to_numpy(dtype="datetime64[ns]")
        self.video_duration = minmax(np.log1p(self.videos["duration_sec"].to_numpy(dtype=float)))
        self.video_ctr = self.videos["ctr"].to_numpy(dtype=float)
        self.video_avd = self.videos["avd_fraction"].to_numpy(dtype=float)
        self.video_entertainment = self.videos["entertainment_score"].to_numpy(dtype=float)
        self.video_topics = self.videos["topic"].astype(str).to_numpy()

    def _build_pair_dataset(self, include_dense: bool) -> PairDataset:
        rng = np.random.default_rng(self.random_state + (17 if include_dense else 3))
        records: list[tuple] = []
        for record in self._iter_pair_records(include_dense):
            if len(records) < self.max_train_pairs:
                records.append(record)
                continue
            replace_at = int(rng.integers(0, len(records) + 1))
            if replace_at < len(records):
                records[replace_at] = record
        sequences = np.vstack([r[0] for r in records]).astype(np.int64)
        item_ids = np.array([r[1] for r in records], dtype=np.int64)
        clicked = np.array([r[2] for r in records], dtype=np.float32)
        if not include_dense:
            return PairDataset(sequences, item_ids, clicked)
        liked = np.array([r[3] for r in records], dtype=np.float32)
        watch = np.array([r[4] for r in records], dtype=np.float32)
        dense = np.vstack([r[5] for r in records]).astype(np.float32)
        return PairDataset(sequences, item_ids, clicked, liked, watch, dense)

    def _iter_pair_records(self, include_dense: bool):
        events = self.interactions.sort_values(["user_id", "timestamp"])
        for user_id, group in events.groupby("user_id", sort=False):
            history: list[int] = []
            for row in group.itertuples(index=False):
                video_id = str(row.video_id)
                if video_id not in self.video_index:
                    continue
                positive_item = self.video_index[video_id] + 1
                sequence = self._sequence_array(history)
                timestamp = pd.Timestamp(row.timestamp)
                if include_dense:
                    dense = self._dense_features(
                        str(user_id),
                        positive_item - 1,
                        timestamp,
                        int(row.candidate_pool_size),
                    )
                    yield sequence, positive_item, 1.0, float(row.liked), float(row.watch_fraction), dense
                else:
                    yield sequence, positive_item, 1.0

                negatives = self._negative_item_ids(str(row.neg_video_ids))
                for negative_item in negatives[: self.max_negatives_per_positive]:
                    if include_dense:
                        dense = self._dense_features(
                            str(user_id),
                            negative_item - 1,
                            timestamp,
                            int(row.candidate_pool_size),
                        )
                        yield sequence, negative_item, 0.0, 0.0, 0.0, dense
                    else:
                        yield sequence, negative_item, 0.0
                history.append(positive_item)

    def _negative_item_ids(self, raw: str) -> list[int]:
        if raw == "none" or pd.isna(raw):
            return []
        ids = []
        for video_id in str(raw).split("|"):
            if video_id in self.video_index:
                ids.append(self.video_index[video_id] + 1)
        return ids

    def _train_retrieval_tower(self, dataset: PairDataset) -> None:
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(self.user_tower.parameters(), lr=2e-3, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()
        self.user_tower.train()
        for _ in range(self.retrieval_epochs):
            for sequences, item_ids, labels in loader:
                sequences = sequences.to(self.device)
                item_ids = item_ids.to(self.device)
                labels = labels.to(self.device)
                user_vec = self.user_tower(sequences)
                item_vec = nn.functional.normalize(self.user_tower.item_embedding(item_ids), dim=-1)
                logits = (user_vec * item_vec).sum(dim=-1) * math.sqrt(self.embedding_dim)
                loss = loss_fn(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.user_tower.parameters(), 1.0)
                optimizer.step()

    def _train_ranker(self, dataset: PairDataset) -> None:
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(self.ranker.parameters(), lr=1.5e-3, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss()
        mse = nn.MSELoss()
        self.user_tower.eval()
        self.ranker.train()
        for _ in range(self.ranking_epochs):
            for sequences, item_ids, dense, clicked, liked, watch in loader:
                sequences = sequences.to(self.device)
                item_ids = item_ids.to(self.device)
                dense = dense.to(self.device)
                clicked = clicked.to(self.device)
                liked = liked.to(self.device)
                watch = watch.to(self.device)
                with torch.no_grad():
                    user_vec = self.user_tower(sequences)
                    item_vec = nn.functional.normalize(self.user_tower.item_embedding(item_ids), dim=-1)
                click_logit, like_logit, watch_logit = self.ranker(user_vec, item_vec, dense)
                loss = (
                    bce(click_logit, clicked)
                    + 0.55 * bce(like_logit, liked)
                    + 0.80 * mse(torch.sigmoid(watch_logit), watch)
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ranker.parameters(), 1.0)
                optimizer.step()

    def _evaluate_sample(self, dataset: PairDataset) -> dict[str, float]:
        size = min(len(dataset), 8_000)
        if size == 0:
            return {"train_rows": 0.0, "click_auc_sample": 0.0, "watch_corr_sample": 0.0}
        rng = np.random.default_rng(self.random_state)
        indices = rng.choice(len(dataset), size=size, replace=False)
        subset = torch.utils.data.Subset(dataset, indices.tolist())
        loader = DataLoader(subset, batch_size=self.batch_size)
        click_true, click_pred, watch_true, watch_pred = [], [], [], []
        self.user_tower.eval()
        self.ranker.eval()
        with torch.no_grad():
            for sequences, item_ids, dense, clicked, _, watch in loader:
                sequences = sequences.to(self.device)
                item_ids = item_ids.to(self.device)
                dense = dense.to(self.device)
                user_vec = self.user_tower(sequences)
                item_vec = nn.functional.normalize(self.user_tower.item_embedding(item_ids), dim=-1)
                click_logit, _, watch_logit = self.ranker(user_vec, item_vec, dense)
                click_true.extend(clicked.cpu().numpy().tolist())
                click_pred.extend(torch.sigmoid(click_logit).cpu().numpy().tolist())
                watch_true.extend(watch.cpu().numpy().tolist())
                watch_pred.extend(torch.sigmoid(watch_logit).cpu().numpy().tolist())
        click_true_arr = np.array(click_true)
        click_pred_arr = np.array(click_pred)
        watch_true_arr = np.array(watch_true)
        watch_pred_arr = np.array(watch_pred)
        return {
            "train_rows": float(len(dataset)),
            "click_auc_sample": float(roc_auc_score(click_true_arr, click_pred_arr))
            if len(np.unique(click_true_arr)) > 1
            else 0.0,
            "watch_corr_sample": float(np.corrcoef(watch_true_arr, watch_pred_arr)[0, 1])
            if np.std(watch_true_arr) > 1e-8 and np.std(watch_pred_arr) > 1e-8
            else 0.0,
        }

    def _refresh_neural_item_vectors(self) -> None:
        self.user_tower.eval()
        with torch.no_grad():
            self.neural_item_vectors = self.user_tower.item_vectors().cpu().numpy()

    def _current_sequence(self, user_id: str) -> np.ndarray:
        history = (
            self.interactions[self.interactions["user_id"] == user_id]
            .sort_values("timestamp")
            .tail(self.max_seq_len)
        )
        item_history = [
            self.video_index[str(video_id)] + 1
            for video_id in history["video_id"].astype(str)
            if str(video_id) in self.video_index
        ]
        return self._sequence_array(item_history)

    def _sequence_from_video_ids(self, video_ids: Sequence[str]) -> np.ndarray:
        item_history = [
            self.video_index[str(video_id)] + 1
            for video_id in video_ids
            if str(video_id) in self.video_index
        ]
        return self._sequence_array(item_history)

    def _sequence_array(self, history: list[int]) -> np.ndarray:
        sequence = np.zeros(self.max_seq_len, dtype=np.int64)
        tail = history[-self.max_seq_len :]
        if tail:
            sequence[-len(tail) :] = np.array(tail, dtype=np.int64)
        return sequence

    def _dense_features(
        self,
        user_id: str,
        item_zero_idx: int,
        timestamp: pd.Timestamp,
        candidate_pool_size: int,
    ) -> np.ndarray:
        user = self.user_rows[user_id]
        topic = self.video_topics[item_zero_idx]
        topic_pref = float(user.get(f"pref_{topic}", 0.0))
        user_concepts = parse_concepts(user.get("user_concepts", "none"))
        concept_match = (
            len(user_concepts & self.video_concepts[item_zero_idx]) / max(len(user_concepts), 1)
            if user_concepts
            else 0.0
        )
        mf_score = float(self.item_factors[item_zero_idx] @ self.user_factors[self.user_index[user_id]])
        hour = int(timestamp.hour)
        hour_sin = math.sin(2 * math.pi * hour / 24)
        hour_cos = math.cos(2 * math.pi * hour / 24)
        device = self._pseudo_device_one_hot(user_id, timestamp)
        features = [
            mf_score,
            float(self.video_popularity[item_zero_idx]),
            float(self.video_ctr[item_zero_idx]),
            float(self.video_avd[item_zero_idx]),
            float(self.video_duration[item_zero_idx]),
            1.0 - abs(float(self.video_entertainment[item_zero_idx]) - float(user["entertainment_pref"])),
            topic_pref,
            float(self._dynamic_recency(np.array([item_zero_idx], dtype=np.int64), timestamp)[0]),
            concept_match,
            float(topic == user["primary_topic"]),
            float(user["user_type"] == "trend_follower"),
            float(user["user_type"] == "specialist"),
            float(user["user_type"] == "generalist"),
            float(user["watcher_type"] == "heavy"),
            hour_sin,
            hour_cos,
            float(timestamp.dayofweek >= 5),
            *device,
            min(float(candidate_pool_size) / 50.0, 1.0),
            0.18 if topic != user["primary_topic"] else 0.0,
        ]
        return np.array(features, dtype=np.float32)

    @staticmethod
    def _dense_feature_names() -> list[str]:
        return [
            "mf_score",
            "popularity",
            "ctr",
            "catalog_avd",
            "duration",
            "entertainment_match",
            "topic_pref",
            "recency",
            "concept_match",
            "same_primary_topic",
            "is_trend_follower",
            "is_specialist",
            "is_generalist",
            "is_heavy_watcher",
            "hour_sin",
            "hour_cos",
            "is_weekend",
            "device_mobile",
            "device_desktop",
            "device_tv",
            "candidate_pool_size",
            "diversity_bonus",
        ]

    @staticmethod
    def _pseudo_device_one_hot(user_id: str, timestamp: pd.Timestamp) -> list[float]:
        key = f"{user_id}-{timestamp.date()}-{timestamp.hour}".encode("utf-8")
        value = int(hashlib.md5(key).hexdigest()[:8], 16) / 0xFFFFFFFF
        if timestamp.hour >= 19 and value < 0.36:
            return [0.0, 0.0, 1.0]
        if value < 0.62:
            return [1.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0]

    def _reason(
        self,
        user_id: str,
        item_zero_idx: int,
        dense_features: np.ndarray,
        retrieval_score: float,
    ) -> str:
        names = self._dense_feature_names()
        if dense_features[names.index("concept_match")] > 0:
            return "Transformer mood vector plus matching concept affinity"
        if dense_features[names.index("same_primary_topic")] > 0:
            return "SASRec user tower found a strong topic/session match"
        if dense_features[names.index("mf_score")] > 0.45:
            return "matrix factorization agrees with similar-user behavior"
        if dense_features[names.index("recency")] > 0.65:
            return "fresh candidate boosted by the ranking network"
        if retrieval_score > 0.7:
            return "high neural retrieval score from the two-tower model"
        return "MTL ranker balanced click, like, and watch-time signals"

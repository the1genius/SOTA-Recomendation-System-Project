from abc import ABC, abstractmethod


class Recommender(ABC):
    """Abstract interface for recommenders."""

    @abstractmethod
    def fit(self, train_data, *args, **kwargs): ...

    @abstractmethod
    def predict(self, user_ids, item_ids=None, *args, **kwargs): ...

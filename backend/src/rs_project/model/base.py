from abc import ABC, abstractmethod


class Recommender(ABC):
    """
    Purpose: Define the minimal fit/predict interface shared by recommenders.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `Recommender` for use in the recommender model interface.
    """

    @abstractmethod
    def fit(self, train_data, *args, **kwargs):
        """
        Purpose: Train, adapt, or validate the model against the provided data interface.
        Inputs: Instance state plus `train_data`, `*args`, `**kwargs`.
        Outputs: The fitted model instance, or None for interface stubs that subclasses implement.
        """
        ...

    @abstractmethod
    def predict(self, user_ids, item_ids=None, *args, **kwargs):
        """
        Purpose: Produce recommendation scores or task predictions from model inputs.
        Inputs: Instance state plus `user_ids`, `item_ids`, `*args`, `**kwargs`.
        Outputs: Prediction tensors, score matrices, or task-output dictionaries for the supplied inputs.
        """
        ...

from rs_project.config.settings import get_settings
from rs_project.ml.training.evaluate import evaluate_recommender


def main() -> None:
    settings = get_settings()
    metrics = evaluate_recommender(settings.data_dir, settings.model_path)
    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()

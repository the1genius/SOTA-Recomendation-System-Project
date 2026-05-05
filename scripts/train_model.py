from rs_project.config.settings import get_settings
from rs_project.ml.training.train import train_from_csv


def main() -> None:
    settings = get_settings()
    metrics = train_from_csv(settings.data_dir, settings.model_path)
    print(f"saved model: {settings.model_path}")
    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()

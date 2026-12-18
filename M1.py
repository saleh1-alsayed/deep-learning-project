"""Train the M1 teacher on the prepared CICIoT2023 split."""
import argparse

from Tiny_NIDS import train_classifier


def build_model(keras, feature_count):
    return keras.Sequential([
        keras.Input(shape=(feature_count,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_classifier("M1", build_model, args.seed)

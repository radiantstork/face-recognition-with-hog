import numpy as np
import global_variables as gv
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
import matplotlib.pyplot as plt
import matplotlib
import joblib

matplotlib.use("TkAgg")


def get_training_data(descriptor_path, hard_negatives):
    positives = []

    for name in gv.CHARACTER_NAMES:
        # descriptors = np.load(f"model_{model_index}/{name}.npy")
        descriptors = np.load(f"{descriptor_path}{name}.npy")
        positives.append(descriptors)
    positives = np.vstack(positives)
    print(f"positives: {positives.shape}")

    # descriptors = np.load(f"model_{model_index}/negatives.npy")
    descriptors = np.load(f"{descriptor_path}negatives.npy")
    negatives = [descriptors]

    if hard_negatives is not None:
        for hard_negatives_index in hard_negatives:
            for name in gv.CHARACTER_NAMES:
                # descriptors = np.load(f"model_{model_index}/hard_negatives_{hard_negatives_index}/{name}.npy")
                descriptors = np.load(f"{descriptor_path}hard_negatives_{hard_negatives_index}/{name}.npy")
                negatives.append(descriptors)

    negatives = np.vstack(negatives)
    print(f"negatives: {negatives.shape}")

    train_descriptors = np.vstack([positives, negatives])
    train_labels = np.concatenate([np.ones(len(positives)), np.zeros(len(negatives))])

    return train_descriptors, train_labels


def train_model(descriptor_path, hard_negatives):
    print(f"Starting training, descriptor path: {descriptor_path}")

    train_descriptors, train_labels = get_training_data(descriptor_path, hard_negatives)
    x_train, x_val, y_train, y_val = train_test_split(
        train_descriptors, train_labels, test_size=0.2, random_state=42
    )

    best_accuracy = 0
    best_c = 0

    for c in gv.C_VALUES:
        model = LinearSVC(C=c)
        model.fit(x_train, y_train)
        acc = model.score(x_val, y_val)

        if acc > best_accuracy:
            best_accuracy = acc
            best_c = c

        print(f"c={c}, acc={acc}")

    print(f"best c value: {best_c}, acc={best_accuracy}")

    final_model = LinearSVC(C=best_c)
    final_model.fit(train_descriptors, train_labels)

    scores = final_model.decision_function(train_descriptors)
    positive_scores = scores[train_labels > 0]
    negative_scores = scores[train_labels <= 0]

    plt.plot(np.sort(positive_scores))
    plt.plot(np.zeros(len(negative_scores) + 20))
    plt.plot(np.sort(negative_scores))
    plt.xlabel("Number of training examples")
    plt.ylabel("Scores")
    plt.legend(["Positive examples", "0", "Negative examples"])
    plt.show()

    return final_model


def run(model_indices, hard_negatives):
    for model_index in model_indices:
        model_hn = hard_negatives[model_index]

        if model_index == 0:
            model = train_model(gv.D_MODEL_0_DESC_PATH, model_hn)
            joblib.dump(model, gv.D_MODEL_0_PATH)
        elif model_index == 1:
            model = train_model(gv.D_MODEL_1_DESC_PATH, model_hn)
            joblib.dump(model, gv.D_MODEL_1_PATH)
        else:
            print(f"WARNING: Model index is {model_index}")
            model = train_model(f"model_{model_index}", model_hn)
            joblib.dump(model, f"model_{model_index}/best.pkl")

        print(f"Saved best detection model for MODEL_{model_index}")

import utilities as u
import global_variables as gv
from sklearn.svm import LinearSVC
from skimage.feature import hog
import resnet
import joblib
import cv2 as cv
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("TkAgg")


def get_training_data():
    descriptors = np.load(gv.C_MODEL_0_DESC_PATH)
    labels = np.load(gv.C_MODEL_0_LABELS_PATH)

    # print(f"{descriptors.shape} descriptors, {labels.shape} labels for MODEL_{model_index}")
    print(f"{descriptors.shape} descriptors, {labels.shape} labels for the classification model")

    return descriptors, labels

    # all_data = []
    # for name in gv.CHARACTER_NAMES:
    #     data = cd.get_positive_descriptors(character_name=name, model_index=model_index, verbose=True,
    #                                        classify_faces=True)
    #     all_data.extend(data)

    # negative_descriptors = np.load(f"model_{model_index}/negatives.npy")
    # hard_negatives = []
    # for i in range(1):
    #     x = []
    #     for name in gv.CHARACTER_NAMES:
    #         desc = np.load(f"model_{model_index}/hard_negatives_{i}/{name}.npy")
    #         x.extend(desc)
    #     hard_negatives.extend(x)
    # negative_descriptors = np.vstack((negative_descriptors, np.array(hard_negatives)))

    # negative_labels = np.array(["other" for _ in range(len(negative_descriptors))])

    # positive_descriptors = np.array([x[0] for x in all_data])
    # positive_labels = np.array([x[1] for x in all_data])

    # descriptors = np.vstack((positive_descriptors, negative_descriptors))
    # labels = np.concatenate((positive_labels, negative_labels))

    # descriptors = np.array([x[0] for x in all_data])
    # labels = np.array([x[1] for x in all_data])


def train_model():
    descriptors, labels = get_training_data()
    print(f"Starting classification training, {len(labels)} descriptors")

    x_train, x_val, y_train, y_val = train_test_split(descriptors, labels, test_size=0.2, random_state=42)
    best_acc = 0
    best_c = None

    for c in gv.C_VALUES:
        model = LinearSVC(multi_class="ovr", C=c)
        model.fit(x_train, y_train)
        acc = model.score(x_val, y_val)

        if acc > best_acc:
            best_acc = acc
            best_c = c

        print(f"c={c}, acc={acc}")

    print(f"best c value: {best_c}, acc={best_acc}")

    model = LinearSVC(multi_class="ovr", C=best_c)
    model.fit(descriptors, labels)

    pred = model.predict(x_val)
    cm = confusion_matrix(y_val, pred, labels=gv.CLASSIFICATION_LABELS)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=gv.CLASSIFICATION_LABELS)
    disp.plot(cmap="Blues", ax=ax)
    plt.title(f"confusion matrix for c={best_c}")
    plt.show()

    return model


def classify_faces(img, img_name, detections, model_data, model):
    gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    result = {name: {"detections": [], "file_names": [], "scores": []} for name in gv.CHARACTER_NAMES}

    for bbox in detections:
        x1, y1, x2, y2 = bbox

        patch = gray_img[y1:y2, x1:x2]
        patch = u.resize_face(patch, model_data["w_size"])

        features = hog(patch, pixels_per_cell=(model_data["cell_size"], model_data["cell_size"]),
                       orientations=model_data["bin_count"],
                       cells_per_block=(model_data["block_size"], model_data["block_size"]), block_norm='L2-Hys',
                       feature_vector=True).reshape(1, -1)

        scores = model.decision_function(features)[0]
        prediction = model.predict(features)[0]
        best_idx = np.argmax(scores)
        score = scores[best_idx]

        if prediction != "other":
            result[prediction]["detections"].append(bbox)
            result[prediction]["file_names"].append(img_name)
            result[prediction]["scores"].append(score)

        # all_scores.append(scores[0][predicted_index])
        # all_predictions.append(prediction)

    return result

    # for i in range(len(detections)):
    #     x1, y1, x2, y2 = detections[i]
    #     prediction = classifications[i]
    #
    #     if prediction == "daphne":
    #         color = (128, 0, 128)
    #     elif prediction == "fred":
    #         color = (255, 255, 255)
    #     elif prediction == "shaggy":
    #         color = (0, 255, 0)
    #     else:
    #         color = (0, 165, 255)
    #
    #     cv.rectangle(img, (x1, y1), (x2, y2), color, 2)
    #
    # u.show_image(img)


# def create_model_and_classify(model_index, get_data, train):
#     if get_data:
#         # descriptors, labels = get_training_data(model_index)
#         descriptors, labels = get_training_data()
#         u.save_file(descriptors, f"classification/model_{model_index}", "descriptors.npy")
#         u.save_file(labels, f"classification/model_{model_index}", "labels.npy")
#
#     if train:
#         descriptors = np.load(f"classification/model_{model_index}/descriptors.npy")
#         labels = np.load(f"classification/model_{model_index}/labels.npy")
#
#         # model = train_model(descriptors=descriptors, labels=labels)
#         joblib.dump(model, f"classification/model_{model_index}/best.pkl")
#
#     # model = joblib.load(f"classification/model_{model_index}/best.pkl")
#     model = joblib.load(gv.C_MODEL_0_PATH)
#
#     # 1. GET FACE DETECTIONS FROM TASK1
#     # detections = np.load("validare/solutia_mea/detections_all_faces.npy")
#     # file_names = np.load("validare/solutia_mea/file_names_all_faces.npy")
#     detections = np.load(f"{gv.TASK_1_RESULTS_PATH}detections_all_faces.npy")
#     file_names = np.load(f"{gv.TASK_1_RESULTS_PATH}file_names_all_faces.npy")
#
#     # 2. PUT THE FACE DETECTIONS IN A DICTIONARY: t[img_name] = detections
#     t = {file_name: [] for file_name in set(file_names)}
#     for i in range(len(file_names)):
#         file_name = file_names[i]
#         detection = detections[i]
#         t[file_name].append(detection)
#
#     # 3. GET MODEL DATA (W, BIAS, SETTINGS)
#     model_data = u.get_full_model_data(model_index, classification=True)
#
#     # 4. DICTIONARY TO STORE THE CLASSIFICATIONS
#     result = {name: {"detections": [], "file_names": [], "scores": []} for name in gv.CHARACTER_NAMES}
#
#     # 5. GENERATE THE CLASSIFICATIONS
#     for file_name in t:
#         # img = cv.imread(f"validare/images/{file_name}")
#         img = cv.imread(f"{gv.IMAGES_PATH}{file_name}")
#         img_detections = t[file_name]
#
#         img_result = classify_faces(img, file_name, img_detections, model_data, model)
#         for name in gv.CHARACTER_NAMES:
#             for key in "detections", "file_names", "scores":
#                 result[name][key].extend(img_result[name][key])
#
#     # 6. SAVE THE CLASSIFICATIONS ON DISK
#     for name in gv.CHARACTER_NAMES:
#         for key in "detections", "file_names", "scores":
#             data = np.array(result[name][key])
#             # u.save_file(data, "validare/solutia_mea/task2", f"{key}_{name}.npy")
#             u.save_file(data, gv.TASK_2_RESULTS_PATH, f"{key}_{name}.npy")


def run(bonus=False):
    if bonus:
        detections = np.load(f"{gv.TASK_1_BONUS_RESULTS_PATH}detections_all_faces.npy")
        file_names = np.load(f"{gv.TASK_1_BONUS_RESULTS_PATH}file_names_all_faces.npy")
        results = resnet.classify_faces(detections, file_names)

        for name in gv.CHARACTER_NAMES:
            for key in "detections", "file_names", "scores":
                data = np.array(results[name][key])
                u.save_file(data, gv.TASK_2_BONUS_RESULTS_PATH, f"{key}_{name}.npy")
        return

    model = joblib.load(gv.C_MODEL_0_PATH)

    # 1. GET FACE DETECTIONS FROM TASK1
    # detections = np.load("validare/solutia_mea/detections_all_faces.npy")
    # file_names = np.load("validare/solutia_mea/file_names_all_faces.npy")
    detections = np.load(f"{gv.TASK_1_RESULTS_PATH}detections_all_faces.npy")
    file_names = np.load(f"{gv.TASK_1_RESULTS_PATH}file_names_all_faces.npy")

    # 2. PUT THE FACE DETECTIONS IN A DICTIONARY: t[img_name] = detections
    t = {file_name: [] for file_name in set(file_names)}
    for i in range(len(file_names)):
        file_name = file_names[i]
        detection = detections[i]
        t[file_name].append(detection)

    # 3. GET MODEL DATA (W, BIAS, SETTINGS)
    model_data = u.get_full_model_data(4, classification=True)

    # 4. DICTIONARY TO STORE THE CLASSIFICATIONS
    result = {name: {"detections": [], "file_names": [], "scores": []} for name in gv.CHARACTER_NAMES}

    # 5. GENERATE THE CLASSIFICATIONS
    for file_name in t:
        # img = cv.imread(f"validare/images/{file_name}")
        img = cv.imread(f"{gv.IMAGES_PATH}{file_name}")
        img_detections = t[file_name]

        img_result = classify_faces(img, file_name, img_detections, model_data, model)
        for name in gv.CHARACTER_NAMES:
            for key in "detections", "file_names", "scores":
                result[name][key].extend(img_result[name][key])

    # 6. SAVE THE CLASSIFICATIONS ON DISK
    for name in gv.CHARACTER_NAMES:
        for key in "detections", "file_names", "scores":
            data = np.array(result[name][key])
            # u.save_file(data, "validare/solutia_mea/task2", f"{key}_{name}.npy")
            u.save_file(data, gv.TASK_2_RESULTS_PATH, f"{key}_{name}.npy")

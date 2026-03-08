import cv2 as cv
import numpy as np
import os
import global_variables as gv
import random
import joblib


def set_seed():
    print(f"Setting seed: {gv.SEED}\n")
    random.seed(gv.SEED)
    np.random.seed(gv.SEED)
    cv.setRNGSeed(gv.SEED)
    os.environ["PYTHONHASHSEED"] = str(gv.SEED)


def show_image(img, title=None):
    if title is None:
        title = "img"

    cv.imshow(title, img)
    cv.waitKey(0)
    cv.destroyAllWindows()


def get_annotations(character_name):
    annotations = np.loadtxt(f"antrenare/{character_name}_annotations.txt", dtype="str")
    annotations = [(str(row[0]), tuple(map(int, row[1:5])), str(row[5])) for row in annotations]
    return annotations


def resize_face(face, w_size):
    h, w = face.shape

    if h > w_size or w > w_size:
        interp = cv.INTER_AREA
    else:
        interp = cv.INTER_CUBIC

    return cv.resize(face, (w_size, w_size), interpolation=interp)


def save_file(file, path, file_name):
    if path is None:
        return

    if not os.path.exists(path):
        os.makedirs(path)
        print(f"Created directory {path}")

    full_path = os.path.join(path, file_name)

    try:
        np.save(str(full_path), file)
        print(f"Saved {file_name} to {full_path}")
    except Exception as e:
        print(f"Failed to save to {full_path}: {e}")


def intersection_over_union(bbox_a, bbox_b):
    x_a = max(bbox_a[0], bbox_b[0])
    y_a = max(bbox_a[1], bbox_b[1])
    x_b = min(bbox_a[2], bbox_b[2])
    y_b = min(bbox_a[3], bbox_b[3])

    inter_area = max(0, x_b - x_a + 1) * max(0, y_b - y_a + 1)

    box_a_area = (bbox_a[2] - bbox_a[0] + 1) * (bbox_a[3] - bbox_a[1] + 1)
    box_b_area = (bbox_b[2] - bbox_b[0] + 1) * (bbox_b[3] - bbox_b[1] + 1)

    iou = inter_area / float(box_a_area + box_b_area - inter_area)

    return iou


def get_model_w_and_bias(model_path):
    # path = ""
    # if classification:
    #     path += "classification/"
    # path += f"model_{model_index}/best.pkl"

    model = joblib.load(model_path)

    w = model.coef_.T
    bias = model.intercept_[0]

    return w, bias


def get_model_settings(model_index):
    model_settings = gv.MODELS[model_index]
    w_size = model_settings["w_size"]
    cell_size = model_settings["cell_size"]
    block_size = model_settings["block_size"]
    bin_count = model_settings["bin_count"]
    return w_size, cell_size, block_size, bin_count


def get_full_model_data(model_index, classification):
    if classification:
        # c_model_0
        w, bias = get_model_w_and_bias(gv.C_MODEL_0_PATH)
    elif model_index == 0:
        # d_model_0
        w, bias = get_model_w_and_bias(gv.D_MODEL_0_PATH)
    elif model_index == 1:
        # d_model_1
        w, bias = get_model_w_and_bias(gv.D_MODEL_1_PATH)
    else:
        print(f"d_model_{model_index} doesn't exist (wrong index)")
        return None

    w_size, cell_size, block_size, bin_count = get_model_settings(model_index)

    model_data = {
        "index": model_index,
        "w": w,
        "bias": bias,
        "w_size": w_size,
        "cell_size": cell_size,
        "block_size": block_size,
        "bin_count": bin_count
    }

    return model_data

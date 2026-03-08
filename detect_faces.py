import os
import glob
import utilities as u
import cv2 as cv
from skimage.feature import hog
import random
import global_variables as gv
import numpy as np
import ntpath
import rcnn

def non_maximal_suppression(image_detections, image_scores, image_size):
    detections = image_detections.copy()

    detections[:, [0, 2]] = np.clip(detections[:, [0, 2]], 0, image_size[1] - 1)
    detections[:, [1, 3]] = np.clip(detections[:, [1, 3]], 0, image_size[0] - 1)

    sorted_indices = np.argsort(image_scores)[::-1]
    detections = detections[sorted_indices]
    scores = image_scores[sorted_indices]

    is_maximal = np.ones(len(image_detections), dtype=bool)
    iou_threshold = 0.3

    for i in range(len(detections)):
        if not is_maximal[i]:
            continue

        for j in range(i + 1, len(detections)):
            if is_maximal[j]:
                iou = u.intersection_over_union(detections[i], detections[j])
                if iou > iou_threshold:
                    is_maximal[j] = False
                else:
                    c_x = (detections[j][0] + detections[j][2]) / 2
                    c_y = (detections[j][1] + detections[j][3]) / 2

                    if detections[i][0] <= c_x <= detections[i][2] and detections[i][1] <= c_y <= detections[i][3]:
                        is_maximal[j] = False

    return detections[is_maximal], scores[is_maximal]


def detections_for_image(img, models_data, min_w_size, visualize=False):
    raw_detections = []
    raw_scores = []

    gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    current_img = gray_img.copy()
    current_scale = 1.0

    while current_img.shape[0] >= min_w_size and current_img.shape[1] >= min_w_size:
        for m in models_data:
            if current_img.shape[0] < m["w_size"] or current_img.shape[1] < m["w_size"]:
                continue

            hog_desc = hog(current_img, pixels_per_cell=(m["cell_size"], m["cell_size"]),
                           orientations=m["bin_count"], cells_per_block=(m["block_size"], m["block_size"]),
                           block_norm="L2-Hys", feature_vector=False)

            num_blocks_in_window = (m["w_size"] // m["cell_size"]) - 1

            for y in range(0, hog_desc.shape[0] - num_blocks_in_window + 1):
                for x in range(0, hog_desc.shape[1] - num_blocks_in_window + 1):
                    descr = hog_desc[y:y + num_blocks_in_window, x:x + num_blocks_in_window].flatten()
                    score = np.dot(descr, m["w"])[0] + m["bias"]

                    if score > gv.SCORE_THRESHOLD:
                        x_min = int((x * m["cell_size"]) / current_scale)
                        y_min = int((y * m["cell_size"]) / current_scale)
                        x_max = int(x_min + m["w_size"] / current_scale)
                        y_max = int(y_min + m["w_size"] / current_scale)

                        raw_detections.append([x_min, y_min, x_max, y_max])
                        raw_scores.append(score)

        current_scale *= gv.PYRAMID_SCALE_FACTOR
        new_size = (int(gray_img.shape[1] * current_scale), int(gray_img.shape[0] * current_scale))
        current_img = cv.resize(gray_img, new_size, interpolation=cv.INTER_AREA)

    final_detections, final_scores = [], []
    if len(raw_scores) > 0:
        print(f"{len(raw_detections)} raw detections", end=", ")
        final_detections, final_scores = non_maximal_suppression(np.array(raw_detections),
                                                                 np.array(raw_scores),
                                                                 img.shape)
        print(f"{len(final_detections)} after NMS")

        if visualize:
            for x1, y1, x2, y2 in final_detections:
                cv.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            u.show_image(img)

    return final_detections, final_scores


def detections_for_all_images(model_indices, image_count=None):
    models_data = [u.get_full_model_data(model_index, classification=False) for model_index in model_indices]

    files = glob.glob(os.path.join(gv.IMAGES_PATH, "*.jpg"))
    if image_count is not None and image_count < len(files):
        files = random.sample(files, image_count)

    all_detections, all_scores, all_file_names = [], [], []

    min_w_size = min([m["w_size"] for m in models_data])

    for file_path in files:
        img = cv.imread(file_path)
        short_name = ntpath.basename(file_path)
        print(short_name, end=": ")

        detections, scores = detections_for_image(img, models_data, min_w_size, False)

        all_detections.append(detections)
        all_scores.append(scores)
        all_file_names.extend([short_name] * len(scores))

    if len(all_scores) > 0:
        return np.vstack(all_detections), np.concatenate(all_scores), np.array(all_file_names)

    return np.array([]), np.array([]), np.array([])


def run(bonus=False):
    print(f"Detecting faces for all images in {gv.IMAGES_PATH}")

    if bonus:
        rcnn.run()
    else:
        detections, scores, file_names = detections_for_all_images(model_indices=[0, 1],
                                                                   image_count=None)

        u.save_file(detections, gv.TASK_1_RESULTS_PATH, "detections_all_faces.npy")
        u.save_file(scores, gv.TASK_1_RESULTS_PATH, "scores_all_faces.npy")
        u.save_file(file_names, gv.TASK_1_RESULTS_PATH, "file_names_all_faces.npy")



files = glob.glob(os.path.join(gv.IMAGES_PATH, "*.jpg"))

annotations = []
with open("test-gt/task1_gt_testare.txt", "r") as f:
    for line in f:
        line = line.split()
        print(line)

        file_name = line[0]
        bbox = [int(x) for x in line[1:]]

        annotations.append((file_name, bbox))
        
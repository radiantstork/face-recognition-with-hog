import global_variables as gv
import utilities as u
import numpy as np
import cv2 as cv
import glob
import os
import random
import ntpath
from skimage.feature import hog
from functools import lru_cache


def get_annotations_dict(file_path):
    annotations = {}

    with open(file_path, "r") as f:
        for line in f:
            line = line.split(maxsplit=1)

            file_name = line[0]
            bbox = tuple([int(x) for x in line[1].split()[:4]])

            if file_name in annotations:
                annotations[file_name].append(bbox)
            else:
                annotations[file_name] = [bbox]

    return annotations


def nms(detections, iou_threshold=0.3):
    comparison_bboxes = []
    scores = []

    for _, bbox, scale, score in detections:
        x1 = bbox[0] / scale
        y1 = bbox[1] / scale
        x2 = bbox[2] / scale
        y2 = bbox[3] / scale

        comparison_bboxes.append((x1, y1, x2, y2))
        scores.append(score)

    comparison_bboxes = np.array(comparison_bboxes)
    scores = np.array(scores)

    sorted_indices = np.argsort(scores)[::-1]

    sorted_comparison_bboxes = comparison_bboxes[sorted_indices]
    original_data_sorted = [detections[i] for i in sorted_indices]

    is_maximal = np.ones(len(sorted_comparison_bboxes), dtype=bool)

    for i in range(len(sorted_comparison_bboxes)):
        if not is_maximal[i]:
            continue

        for j in range(i + 1, len(sorted_comparison_bboxes)):
            if is_maximal[j]:
                iou = u.intersection_over_union(sorted_comparison_bboxes[i],
                                                sorted_comparison_bboxes[j])

                if iou > iou_threshold:
                    is_maximal[j] = False
                else:
                    c_x = (sorted_comparison_bboxes[j][0] + sorted_comparison_bboxes[j][2]) / 2
                    c_y = (sorted_comparison_bboxes[j][1] + sorted_comparison_bboxes[j][3]) / 2

                    if (sorted_comparison_bboxes[i][0] <= c_x <= sorted_comparison_bboxes[i][2] and
                            sorted_comparison_bboxes[i][1] <= c_y <= sorted_comparison_bboxes[i][3]):
                        is_maximal[j] = False

    final_detections = [original_data_sorted[i] for i in range(len(original_data_sorted)) if is_maximal[i]]

    return final_detections


@lru_cache(maxsize=10)
def cached_read(path):
    return cv.imread(path, cv.IMREAD_GRAYSCALE)


def get_descriptors(model_indices, detections, iteration_index):
    # for each model index, you have 400 images in total (100 per character), each one with false positives
    # for each 100-image set, select the top 250 false positives
    # this will lead to 1000 false positives per model

    models_data = [u.get_full_model_data(i, classification=False) for i in model_indices]
    for model_data in models_data:
        print(f"Model {model_data['index']}:")

        for name in gv.CHARACTER_NAMES:
            false_positives = detections[model_data["index"]][name]
            false_positives.sort(key=lambda x: -x[3])
            fp_count = 250 if len(false_positives) > 250 else len(false_positives)
            print(f"\t{name}: top {fp_count} false positives")

            descriptors = []
            for file_name, bbox, scale, score in false_positives[:fp_count]:
                img = cached_read(f"antrenare/{name}/{file_name}")
                new_size = int(img.shape[1] * scale), int(img.shape[0] * scale)
                img = cv.resize(img, new_size, interpolation=cv.INTER_AREA)

                x1, y1, x2, y2 = bbox
                patch = img[y1:y2, x1:x2]
                # print(patch.shape)
                # u.show_image(patch)

                features = hog(patch, pixels_per_cell=(model_data["cell_size"], model_data["cell_size"]),
                               orientations=model_data["bin_count"],
                               cells_per_block=(model_data["block_size"], model_data["block_size"]),
                               block_norm='L2-Hys', feature_vector=True)
                descriptors.append(features)

            u.save_file(descriptors, f"model_{model_data['index']}/hard_negatives_{iteration_index}",
                        f"{name}.npy")


def run(model_indices, imgs_per_character, iteration_index):
    # imgs_per_character: how many training images per folder (4 folders: daphne, fred, shaggy, velma)
    # hard_negatives_count: for selecting the top N best scores out of ALL hard negatives

    # IDEA: you mine hard negatives for each model separately. get a list of the post-NMS detections, under
    # the format [(img_name, bbox, scale, score)]. reverse sort the list by score, and then iterate through
    # the detections, picking one only if it's not a face, until N hard negatives have been reached

    models_data = [u.get_full_model_data(i, classification=False) for i in model_indices]

    min_w_size = min(model_data["w_size"] for model_data in models_data)

    global_fp_all_models = {i: {name: [] for name in gv.CHARACTER_NAMES} for i in model_indices}
    total_detection_count_all_models = {i: 0 for i in model_indices}

    for name in gv.CHARACTER_NAMES:
        print(name)

        annotations_dict = get_annotations_dict(f"antrenare/{name}_annotations.txt")

        images_path = f"antrenare/{name}"
        files = glob.glob(os.path.join(images_path, "*.jpg"))
        files = random.sample(files, imgs_per_character)

        detections_for_each_model = {i: [] for i in model_indices}

        for file_path in files:
            original_img = cv.imread(file_path)
            gray_img = cv.cvtColor(original_img, cv.COLOR_BGR2GRAY)
            short_name = ntpath.basename(file_path)
            print(short_name)

            current_img = gray_img.copy()
            current_scale = 1.0

            current_img_detections_for_each_model = {i: [] for i in model_indices}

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
                                x1 = x * m["cell_size"]
                                y1 = y * m["cell_size"]
                                x2 = x1 + m["w_size"]
                                y2 = y1 + m["w_size"]

                                current_img_detections_for_each_model[m["index"]].append((short_name,
                                                                                          (x1, y1, x2, y2),
                                                                                          current_scale,
                                                                                          score))

                current_scale *= gv.PYRAMID_SCALE_FACTOR
                new_size = (int(gray_img.shape[1] * current_scale), int(gray_img.shape[0] * current_scale))
                current_img = cv.resize(gray_img, new_size, interpolation=cv.INTER_AREA)

            for model_index in model_indices:
                print(f"\tModel {model_index}: ", end="")
                print(f"{len(current_img_detections_for_each_model[model_index])} raw detections", end=", ")

                if len(current_img_detections_for_each_model[model_index]) == 0:
                    print("0 after NMS, 0 false positives")
                else:
                    # APPLY NMS
                    final_detections = nms(current_img_detections_for_each_model[model_index])
                    print(f"{len(final_detections)} after NMS", end=", ")
                    total_detection_count_all_models[model_index] += len(final_detections)

                    false_positive_detections = []
                    bboxes = annotations_dict[short_name]
                    for i in range(len(final_detections)):
                        bbox = final_detections[i][1]
                        scale = final_detections[i][2]
                        x1, y1, x2, y2 = bbox
                        x1 /= scale
                        y1 /= scale
                        x2 /= scale
                        y2 /= scale
                        is_face = False
                        for annotation in bboxes:
                            if u.intersection_over_union(annotation, (x1, y1, x2, y2)) >= 0.15:
                                is_face = True
                                break
                        if not is_face:
                            false_positive_detections.append(final_detections[i])

                    print(f"{len(false_positive_detections)} false positives")
                    detections_for_each_model[model_index].extend(false_positive_detections)

                    # original_img_copy = original_img.copy()
                    # for _, bbox, img_scale, _ in final_detections:
                    #     x1 = int(bbox[0] / img_scale)
                    #     y1 = int(bbox[1] / img_scale)
                    #     x2 = int(bbox[2] / img_scale)
                    #     y2 = int(bbox[3] / img_scale)
                    #     cv.rectangle(original_img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    # u.show_image(original_img_copy)

        for model_index in model_indices:
            count_fp = len(detections_for_each_model[model_index])
            print(f"Model {model_index}: {count_fp} false positives for {name}", end=" ")
            print(f"(out of {total_detection_count_all_models[model_index]})")
            global_fp_all_models[model_index][name].extend(detections_for_each_model[model_index])
        print()

    get_descriptors(model_indices, global_fp_all_models, iteration_index)

import utilities as u
import os
import glob
import cv2 as cv
import numpy as np
from skimage.feature import hog


def intersects_with_faces_iou(bboxes, point, w_size):
    patch = (point[0], point[1], point[0] + w_size, point[1] + w_size)
    for bbox in bboxes:
        if u.intersection_over_union(bbox, patch) >= 0.25:
            return True
    return False


def generate_random_negative_patches(patch_count, w_size, bboxes):
    coords = set()
    x_max = 480 - w_size
    y_max = 360 - w_size

    while len(coords) < patch_count:
        x = np.random.randint(0, x_max)
        y = np.random.randint(0, y_max)

        if not intersects_with_faces_iou(bboxes, (x, y), w_size):
            if (x, y) not in coords:
                coords.add((x, y))

    return list(coords)


def get_positive_descriptors(character_name, model_index, verbose=False, classify_faces=False):
    # model_index=0: model for small faces (window_size=36x36, train with 18x18 to 64x64)
    # model_index=1: model for bigger faces (window_size=96x96, train with >64x64)

    if verbose:
        print(f"Getting positive descriptors for {character_name} for MODEL_{model_index}")
        print(f"Face classification: {classify_faces}")

    w_size, cell_size, block_size, bin_count = u.get_model_settings(model_index)

    images_path = os.path.join(f"antrenare/{character_name}", '*.jpg')
    files = glob.glob(images_path)

    annotations = u.get_annotations(character_name)
    annotations_idx = 0

    descriptors = []

    for i in range(len(files)):
        img = cv.imread(files[i], cv.IMREAD_GRAYSCALE)
        img_name = os.path.basename(files[i])

        bboxes = []
        while annotations_idx < len(annotations) and img_name == annotations[annotations_idx][0]:
            if classify_faces:
                bboxes.append((annotations[annotations_idx][1], annotations[annotations_idx][2]))
            else:
                bboxes.append(annotations[annotations_idx][1])
            annotations_idx += 1

        for bbox in bboxes:
            if classify_faces:
                if bbox[1] == "unknown":
                    continue
                x1, y1, x2, y2 = bbox[0]
            else:
                x1, y1, x2, y2 = bbox

            w = x2 - x1
            h = y2 - y1

            if model_index == 0 and (w < 18 or h < 18 or w > 64 or h > 64):
                continue
            elif model_index == 1 and (w < 64 or h < 64):
                continue
            elif model_index == 2 and (w < 32 or h < 32 or w > 128 or h > 128):
                continue
            elif model_index == 3 and (w < 48 or h < 48):
                continue
            elif model_index == 4 and (w < 48 or h < 48):
                continue

            face = img[y1:y2, x1:x2]
            face = u.resize_face(face, w_size)
            flipped_face = np.fliplr(face)

            for example in face, flipped_face:
                features = hog(example, pixels_per_cell=(cell_size, cell_size), orientations=bin_count,
                               cells_per_block=(block_size, block_size), block_norm='L2-Hys',
                               feature_vector=True)

                if classify_faces:
                    descriptors.append((features, bbox[1]))
                else:
                    descriptors.append(features)

    if not classify_faces:
        descriptors = np.array(descriptors)
        if verbose:
            print(f"{descriptors.shape} examples")
    elif verbose:
        print(f"{len(descriptors)} examples")
    print()

    return descriptors


def get_negative_descriptors(model_index, patches_per_img):
    w_size, cell_size, block_size, bin_count = u.get_model_settings(model_index)
    descriptors = []

    for character_name in "daphne", "fred", "shaggy", "velma":
        images_path = os.path.join(f"antrenare/{character_name}", '*.jpg')
        files = glob.glob(images_path)

        annotations = u.get_annotations(character_name)
        annotations_idx = 0

        for i in range(len(files)):
            img = cv.imread(files[i], cv.IMREAD_GRAYSCALE)
            img_name = os.path.basename(files[i])

            bboxes = []
            while annotations_idx < len(annotations) and img_name == annotations[annotations_idx][0]:
                bboxes.append(annotations[annotations_idx][1])
                annotations_idx += 1

            random_patches = generate_random_negative_patches(patches_per_img, w_size, bboxes)
            for x, y in random_patches:
                patch = img[y:y + w_size, x:x + w_size]

                features = hog(patch, pixels_per_cell=(cell_size, cell_size), orientations=bin_count,
                               cells_per_block=(block_size, block_size), block_norm='L2-Hys',
                               feature_vector=True)
                descriptors.append(features)

    descriptors = np.array(descriptors)
    return descriptors


def run(model_indices, positives, negatives):
    character_names = ["daphne", "fred", "shaggy", "velma"]

    for model_index in model_indices:
        pos_examples_count = 0

        if positives[model_index]:
            print(f"Getting positive descriptors for model {model_index}")

            for name in character_names:
                print(f"Getting descriptors for {name}")

                descriptors = get_positive_descriptors(name, model_index)
                descriptor_count = len(descriptors)
                pos_examples_count += descriptor_count

                print(f"Descriptor array shape: {descriptors.shape}")
                u.save_file(descriptors, f"model_{model_index}", f"{name}.npy")

            print(f"{pos_examples_count} total positive examples for model {model_index}\n")

        if negatives[model_index]:
            print(f"Getting negative descriptors for model {model_index}")

            patches_per_img = negatives[model_index]
            # patches_per_img = (pos_examples_count * 3) // 4000 + 1

            print(f"{patches_per_img} patches per image, {patches_per_img * 4000} total examples")

            descriptors = get_negative_descriptors(model_index, patches_per_img)
            print(f"Descriptor array shape: {descriptors.shape}")

            u.save_file(descriptors, f"model_{model_index}", "negatives.npy")

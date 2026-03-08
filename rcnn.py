import os
import torch
import numpy as np
from PIL import Image
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms as T
import utilities as u
import global_variables as gv


def get_rcnn_detections(model, device):
    model.eval()
    model.to(device)
    transform = T.ToTensor()

    all_boxes = []
    all_scores = []
    all_filenames = []

    files = [f for f in os.listdir(gv.IMAGES_PATH)]

    with torch.no_grad():
        for file_name in files:
            print(f"{file_name}: ", end="")

            path = os.path.join(gv.IMAGES_PATH, file_name)
            img = Image.open(path).convert("RGB")
            img_tensor = transform(img).to(device)

            predictions = model([img_tensor])

            boxes = predictions[0]["boxes"].cpu().numpy()
            scores = predictions[0]["scores"].cpu().numpy()

            mask = scores >= 0.5
            boxes = boxes[mask]
            scores = scores[mask]

            all_boxes.extend(boxes)
            all_scores.extend(scores)
            all_filenames.extend([file_name] * len(scores))

            print(f"{len(scores)} detections")

    return np.array(all_boxes), np.array(all_scores), np.array(all_filenames)


def get_model():
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    return model


def run():
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device('cpu')
    model = get_model()
    model.load_state_dict(torch.load(gv.D_MODEL_BONUS_PATH, map_location=device))

    detections, scores, file_names = get_rcnn_detections(model, device)

    u.save_file(detections, gv.TASK_1_BONUS_RESULTS_PATH, "detections_all_faces.npy")
    u.save_file(scores, gv.TASK_1_BONUS_RESULTS_PATH, "scores_all_faces.npy")
    u.save_file(file_names, gv.TASK_1_BONUS_RESULTS_PATH, "file_names_all_faces.npy")

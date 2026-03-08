import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import global_variables as gv


def classify_faces(detections, file_names):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.resnet18()
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 4)
    model.load_state_dict(torch.load(gv.C_MODEL_BONUS_PATH, map_location=device))
    model.to(device)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    results = {name: {"detections": [], "file_names": [], "scores": []} for name in gv.CHARACTER_NAMES}

    with torch.no_grad():
        for i in range(len(file_names)):
            img_name = file_names[i]
            bbox = detections[i]

            full_img = Image.open(f"{gv.IMAGES_PATH}{img_name}").convert("RGB")
            face_crop = full_img.crop((bbox[0], bbox[1], bbox[2], bbox[3]))

            input_tensor = preprocess(face_crop).unsqueeze(0).to(device)

            outputs = model(input_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)

            score, class_idx = torch.max(probs, 1)
            character_name = gv.CHARACTER_NAMES[class_idx.item()]

            results[character_name]["detections"].append(bbox.tolist())
            results[character_name]["file_names"].append(img_name)
            results[character_name]["scores"].append(score.item())

    return results


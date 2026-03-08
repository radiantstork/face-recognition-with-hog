1. IMPORTED LIBRARIES 
GOOGLE COLAB:
torch==2.9.0+cu126
torchvision==0.24.0+cu126
Pillow==11.3.0
numpy==2.0.2
scikit-learn==1.6.1

PYCHARM:
torch==2.9.1+cpu
torchvision==0.24.1+cpu
opencv-python==4.12.0
numpy==2.2.6
scikit-image==0.25.2
scikit-learn==1.7.2
joblib==1.5.2
Pillow==11.3.0
matplotlib==3.10.7


2. RUNNING THE PROJECT 
- PREREQUISITES (global_variables.py)
	- Set a directory path for each model (to load them from disk): D_MODEL_0_PATH, D_MODEL_1_PATH, C_MODEL_0_PATH, D_MODEL_BONUS_PATH, C_MODEL_BONUS_PATH.
	
	- Set a directory path for the descriptors of each model: D_MODEL_0_DESC_PATH, D_MODEL_1_DESC_PATH, C_MODEL_0_DESC_PATH.
	
	- Set a directory path for the labels of the classification model: C_MODEL_0_LABELS_PATH.
	
	- Set a directory path for loading the test images: IMAGES_PATH.
	
	- Set a directory path for saving the task 1 face-detection results: TASK_1_RESULTS_PATH.
	
	- Set a directory path for saving the task 1 face-detection results using the bonus model: TASK_1_BONUS_RESULTS_PATH.
	
	- Set a directory path for loading the task 1 ground-truth: TASK_1_GT_PATH.
	
	- Set a directory path for saving the task 2 face classification results: TASK_2_RESULTS_PATH.
	
	- Set a directory path for saving the task 2 face classification results using the bonus model: TASK_2_BONUS_RESULTS_PATH. 
	
	- Set a directory path for loading the task 2 ground-truth: TASK_2_GT_PATH.
	
- TASK 1: 
	- To perform face detection on the images in IMAGE_PATH and save the results on disk in TASK_1_RESULTS_PATH, call "df.run()".
	
	- To evaluate the average precision of the resulting detections, call "es.evaluate_results_task1(gv.TASK_1_RESULTS_PATH, gv.TASK_1_GT_PATH, False)".
	
- TASK 1 (BONUS, Faster R-CNN):
	- To perform face detection on the images in IMAGE_PATH using a Faster-RCNN architecture and save the results on disk in TASK_1_BONUS_RESULTS_PATH, call "df.run(bonus=True)".
	
	- To evaluate the average precision of the resulting detections, call "es.evaluate_results_task1(gv.TASK_1_BONUS_RESULTS_PATH, gv.TASK_1_GT_PATH, False)".
	
- TASK 2:
	- To perform face recognition on the detections stored in TASK_1_RESULTS_PATH for the images in IMAGE_PATH and to save the results on disk in TASK_2_RESULTS_PATH, call "fc.run()".
	
	- To evaluate the average precision for a specific character, call "es.evaluate_results_task2(gv.TASK_2_RESULTS_PATH, gv.TASK_2_GT_PATH, name)", where "name" is either "daphne", "fred", "shaggy", or "velma".
	
- TASK 2 (BONUS, ResNet-18):
	- To perform face recognition on the detections stored in TASK_1_BONUS_RESULTS_PATH for the images in IMAGE_PATH and to save the results on disk in TASK_2_BONUS_RESULTS_PATH, call "fc.run(bonus=True)".
	
	- To evaluate the average precision for a specific character, call "es.evaluate_results_task2(gv.TASK_2_BONUS_RESULTS_PATH, gv.TASK_2_GT_PATH, name)", where "name" is either "daphne", "fred", "shaggy", or "velma".

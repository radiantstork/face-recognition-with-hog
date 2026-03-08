D_MODEL_0_PATH = "detection_model_0/d_model_0.pkl"
D_MODEL_0_DESC_PATH = "detection_model_0/"

D_MODEL_1_PATH = "detection_model_1/d_model_1.pkl"
D_MODEL_1_DESC_PATH = "detection_model_1/"

D_MODEL_BONUS_PATH = "detection_model_bonus/d_model_bonus.pth"

C_MODEL_0_PATH = "classification_model_0/c_model_0.pkl"
C_MODEL_0_DESC_PATH = "classification_model_0/descriptors.npy"
C_MODEL_0_LABELS_PATH = "classification_model_0/labels.npy"

C_MODEL_BONUS_PATH = "classification_model_bonus/c_model_bonus.pth"

# IMAGES_PATH = "validare/images/"
IMAGES_PATH = "test-images/"

TASK_1_RESULTS_PATH = "task_1_results/"
TASK_1_BONUS_RESULTS_PATH = "task_1_bonus_results/"
# TASK_1_GT_PATH = "validare/task1_gt_validare.txt"
TASK_1_GT_PATH = "test-gt/task1_gt_testare.txt"

TASK_2_RESULTS_PATH = "task_2_results/"
TASK_2_BONUS_RESULTS_PATH = "task_2_bonus_results/"
# TASK_2_GT_PATH = "validare/"
TASK_2_GT_PATH = "test-gt/"


SEED = 42
print(f"seed={SEED}")

PYRAMID_SCALE_FACTOR = 0.9
SCORE_THRESHOLD = 0
print(f"pyramid_scale_factor={PYRAMID_SCALE_FACTOR}")
print(f"score_threshold={SCORE_THRESHOLD}")

CHARACTER_NAMES = ["daphne", "fred", "shaggy", "velma"]
CLASSIFICATION_LABELS = CHARACTER_NAMES.copy() + ["other"]

C_VALUES = 100, 10, 1, 0.1, 0.01, 0.001, 0.0001, 0.00001

# 18X18 TO 64X64
MODEL_0 = {
    "w_size": 36,
    "cell_size": 4,
    "block_size": 2,
    "bin_count": 9,
}

# >64x64
MODEL_1 = {
    "w_size": 96,
    "cell_size": 8,
    "block_size": 2,
    "bin_count": 9,
}

# CLASSIFICATION MODEL
MODEL_4 = {
    "w_size": 72,
    "cell_size": 6,
    "block_size": 2,
    "bin_count": 9
}

MODELS = {0: MODEL_0, 1: MODEL_1, 4: MODEL_4}

for i in MODELS:
    print(f"MODEL {i}")

    model_settings = MODELS[i]
    w_size = model_settings["w_size"]
    cell_size = model_settings["cell_size"]
    block_size = model_settings["block_size"]
    bin_count = model_settings["bin_count"]

    print(f"window_size={w_size}x{w_size}")
    print(f"cell_size={cell_size}")
    print(f"block_size={block_size}")
    print(f"bin_count={bin_count}")

    cells_per_dimension = w_size // cell_size
    blocks_per_dimension = cells_per_dimension - block_size + 1
    total_blocks = blocks_per_dimension ** 2
    features_per_block = block_size ** 2 * bin_count
    descriptor_size = total_blocks * features_per_block

    print(f"descriptor_size={descriptor_size}\n")

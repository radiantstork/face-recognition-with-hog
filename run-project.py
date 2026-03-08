import joblib
import utilities as u
import model_training as mt
import face_classification as fc
import global_variables as gv
import detect_faces as df
import evalueaza_solutie as es

u.set_seed()

# (OPTIONAL) Train d_model_0 and save it:
# mt.run([0], hard_negatives={0: [0, 1, 2, 3, 4]})

# (OPTIONAL) Train d_model_1 and save it:
# mt.run([1], hard_negatives={1: [0, 1, 2, 3, 4]})

# (OPTIONAL) Train c_model_0 and save it:
# c_model_0 = fc.train_model()
# joblib.dump(c_model_0, gv.C_MODEL_0_PATH)

# 1. FACE DETECTION (HOG DESCRIPTORS)
# df.run()
es.evaluate_results_task1(gv.TASK_1_RESULTS_PATH, gv.TASK_1_GT_PATH, False)

# 2. BONUS FACE DETECTION (Faster-RCNN architecture)
# df.run(bonus=True)
es.evaluate_results_task1(gv.TASK_1_BONUS_RESULTS_PATH, gv.TASK_1_GT_PATH, False)

# 3. FACE RECOGNITION (HOG DESCRIPTORS)
# fc.run()
final_score = 0.0
for name in gv.CHARACTER_NAMES:
    avg_prec = round(es.evaluate_results_task2(gv.TASK_2_RESULTS_PATH,
                                               f"test-gt/task2_{name}_gt_testare.txt", name), 4)
    print(f"{name}: {avg_prec}")
    final_score += avg_prec
final_score *= 10 / 6
print(final_score)

# 4. BONUS FACE RECOGNITION (ResNet-18 architecture)
# fc.run(bonus=True)
final_score = 0.0
for name in gv.CHARACTER_NAMES:
    file = f"task2_{name}_gt_testare.txt"
    avg_prec = round(es.evaluate_results_task2(gv.TASK_2_BONUS_RESULTS_PATH,
                                               f"{gv.TASK_2_GT_PATH}{file}", name), 4)

    print(f"{name}: {avg_prec}")
    final_score += avg_prec
final_score *= 10 / 6
print(final_score)

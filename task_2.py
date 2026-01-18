import cv2
import numpy as np

from lab.CNNHelper import CNNHelper

cnn_helper = CNNHelper("./tempfiles/CNN_characters.h5")

# get the detections from the first part of the project
task1_answer_path = "./answers/test/task1/"
detections_task1 = np.load(task1_answer_path + "detections_all_faces.npy", allow_pickle=True, fix_imports=True, encoding='latin1')
scores_task1 = np.load(task1_answer_path + "scores_all_faces.npy", allow_pickle=True, fix_imports=True, encoding='latin1')
file_names_task1 = np.load(task1_answer_path + "file_names_all_faces.npy", allow_pickle=True, fix_imports=True, encoding='latin1')

class_names = ['shaggy', 'daphne', 'fred', 'negative', 'unknown', 'velma']

detections_shaggy = []
scores_shaggy = []
file_names_shaggy = []

detections_daphne = []
scores_daphne = []
file_names_daphne = []

detections_fred = []
scores_fred = []
file_names_fred = []

detections_velma = []
scores_velma = []
file_names_velma = []

for index in range(len(detections_task1)):
    image_name = file_names_task1[index]
    x_min = detections_task1[index][0]
    y_min = detections_task1[index][1]
    x_max = detections_task1[index][2]
    y_max = detections_task1[index][3]

    image_path = ".\\testare\\" + image_name
    image = cv2.imread(image_path)
    face = image[y_min:y_max, x_min:x_max]
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    scores = cnn_helper.predict_photo_directly(face)

    # get the character with the highest score
    max_score = max(scores)
    max_index = list(scores).index(max_score)
    if class_names[max_index] == "negative" or class_names[max_index] == "unknown":
        continue
    if class_names[max_index] == "shaggy":
        detections_shaggy.append(detections_task1[index])
        scores_shaggy.append(scores[max_index])
        file_names_shaggy.append(file_names_task1[index])
    if class_names[max_index] == "daphne":
        detections_daphne.append(detections_task1[index])
        scores_daphne.append(scores[max_index])
        file_names_daphne.append(file_names_task1[index])
    if class_names[max_index] == "fred":
        detections_fred.append(detections_task1[index])
        scores_fred.append(scores[max_index])
        file_names_fred.append(file_names_task1[index])
    if class_names[max_index] == "velma":
        detections_velma.append(detections_task1[index])
        scores_velma.append(scores[max_index])
        file_names_velma.append(file_names_task1[index])

#save all the detections
path = "./answers/test/task2/"
#create the directory if it does not exist


import os
if not os.path.exists(path):
    os.makedirs(path)

#print all the sizes
print(len(detections_shaggy))
print(len(detections_daphne))
print(len(detections_fred))
print(len(detections_velma))

np.save(path + "detections_shaggy.npy", detections_shaggy)
np.save(path + "scores_shaggy.npy", scores_shaggy)
np.save(path + "file_names_shaggy.npy", file_names_shaggy)

np.save(path + "detections_daphne.npy", detections_daphne)
np.save(path + "scores_daphne.npy", scores_daphne)
np.save(path + "file_names_daphne.npy", file_names_daphne)

np.save(path + "detections_fred.npy", detections_fred)
np.save(path + "scores_fred.npy", scores_fred)
np.save(path + "file_names_fred.npy", file_names_fred)

np.save(path + "detections_velma.npy", detections_velma)
np.save(path + "scores_velma.npy", scores_velma)
np.save(path + "file_names_velma.npy", file_names_velma)



from DataProcessing import DataProcessing
import os
import shutil

dataProcessing = DataProcessing()

print("processing daphne's data")
dataProcessing.getCharacterPhotos("daphne")
print("processing shaggy's data")
dataProcessing.getCharacterPhotos("shaggy")
print("processing fred's data")
dataProcessing.getCharacterPhotos("fred")
print("processing velma's data")
dataProcessing.getCharacterPhotos("velma")

dataProcessing.extractNegativeSamples(40000)

# folder1 = "./processed/negative"
# folder2 = "./lab/data/exempleNegative"

def copy_files(folder1, folder2):
    if not os.path.exists(folder2):
        os.makedirs(folder2)
    for filename in os.listdir(folder1):
        number_of_files = len(os.listdir(folder2))
        shutil.copy(folder1 + "/" + filename, folder2 + "/" + str(number_of_files) + ".jpg")

daphne_folder = dataProcessing.processed_folder + "daphne/"
shaggy_folder = dataProcessing.processed_folder + "shaggy/"
fred_folder = dataProcessing.processed_folder + "fred/"
velma_folder = dataProcessing.processed_folder + "velma/"
unknown_folder = dataProcessing.processed_folder + "unknown/"
negative_folder = dataProcessing.processed_folder + "negative/"
binary_positive_folder = "./tempfile/binary/positive"
binary_negative_folder = "./tempfile/binary/negative"

copy_files(daphne_folder, binary_positive_folder)
copy_files(shaggy_folder, binary_positive_folder)
copy_files(fred_folder, binary_positive_folder)
copy_files(velma_folder, binary_positive_folder)
copy_files(unknown_folder, binary_positive_folder)

copy_files(negative_folder, binary_negative_folder)
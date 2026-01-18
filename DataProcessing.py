import os
import cv2
import numpy as np


class DataProcessing:
    def __init__(self):
        self.training_folder = "./antrenare/"
        self.processed_folder = ("./tempfile/characters/")
        self.character_list = ["daphne", "shaggy", "fred", "velma"]

    def getCharacterPhotos(self, character):
        character_folder = self.training_folder + character + "/"
        character_annotations = self.training_folder + character + "_annotations.txt"
        cnt = 0
        for line in open(character_annotations):
            line = line.strip()
            if line == "":
                continue
            line = line.split(" ")
            image_name = line[0]
            character_bounds = line[1:5]
            character_bounds = [int(x) for x in character_bounds]
            name = line[5]
            folderName = self.processed_folder + name
            image = cv2.imread(character_folder + image_name)
            character_image = image[character_bounds[1]:character_bounds[3], character_bounds[0]:character_bounds[2]]
            #save the image to a folder
            os.makedirs(folderName + "/", exist_ok=True)
            cv2.imwrite(folderName + f"/{len(os.listdir(folderName))}.jpg", character_image)

    # this function is commented because there are no duplicates
    # def removeDuplicates(self):
    #     for folder in os.listdir(self.processed_folder):
    #         folderPath = self.processed_folder + folder + "/"
    #         images = os.listdir(folderPath)
    #         image_list = [cv2.imread(folderPath + img) for img in images]
    #         for i in range(len(image_list)):
    #             image1 = image_list[i]
    #             # print("Checking", folderPath + images[i])
    #             for j in range(i+1, len(image_list)):
    #                 image2 = image_list[j]
    #                 if image1.shape == image2.shape and not(np.bitwise_xor(image1,image2).any()):
    #                     print("Duplicate", folderPath + images[j], "removed")
    #                     # os.remove(folderPath + images[j])

    def isNegativeSample(self, x, y, character_bounds, size):
        """
        check if a sample overlaps with any character bounds
        """
        for bound in character_bounds:
            if x > bound[0] - size and x < bound[2] + size and y > bound[1] - size and y < bound[3] + size:
                return False
        return True
    def extractNegativeSamples(self, number_of_samples, size=64):
        """
        read the photos from the training folder and extract random samples
        that do not overlap with any character bounds
        """

        total_photos = 0
        for character in self.character_list:
            total_photos += len(os.listdir(self.training_folder + character + "/"))

        samples_per_image = number_of_samples // total_photos
        for character in self.character_list:
            character_folder = self.training_folder + character + "/"
            character_annotations_path = self.training_folder + character + "_annotations.txt"
            # read character annotations and parse them
            character_annotations = []
            for line in open(character_annotations_path):
                line = line.strip()
                if line == "":
                    continue
                line = line.split(" ")
                image_name = line[0]
                character_bounds = line[1:5]
                character_bounds = [int(x) for x in character_bounds]
                name = line[5]
                character_annotations.append((image_name, character_bounds, name))

            for image_name in os.listdir(character_folder):
                image_path = character_folder + image_name
                image = cv2.imread(image_path)
                image_height, image_width, _ = image.shape
                character_bounds = []
                for annotation in character_annotations:
                    if annotation[0] == image_name:
                        character_bounds.append(annotation[1])
                # print(character_bounds)
                for i in range(samples_per_image):
                    x = np.random.randint(0, image_width - size)
                    y = np.random.randint(0, image_height - size)
                    # print(x, y)
                    if self.isNegativeSample(x, y, character_bounds, size):
                        negative_sample = image[y:y+size, x:x+size]
                        os.makedirs(self.processed_folder + "negative/", exist_ok=True)
                        number_of_files = len(os.listdir(self.processed_folder + 'negative/'))
                        cv2.imwrite(self.processed_folder + "negative/" + f"{number_of_files}.jpg", negative_sample)
                        if number_of_files % 100 == 0:
                            print(number_of_files)
                        # print("Saved negative sample")
                    else:
                        i -= 1
                        # print("Negative sample overlaps with character bounds")

    def get_square_photos(self, photo, size, offset):
        """
        gets a photo and returns all the squares of size x size with offset between
        """
        squares = []
        print(photo.shape)
        height, width, _ = photo.shape
        for i in range(0, height - size, offset):
            for j in range(0, width - size, offset):
                squares.append(photo[i:i+size, j:j+size])
        return squares

    def read_photos(self, folder):
        """
        reads all the photos from a folder and returns them and their names as a list
        """
        photos = []
        names = []
        for name in os.listdir(folder):
            photo = cv2.imread(folder + name)
            #convert to RGB
            photo = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)
            photos.append(photo)
            names.append(name)
        return np.array(names), np.array(photos)

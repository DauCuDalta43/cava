import os


class Parameters:
    def __init__(self):
        # Use relative paths instead of absolute
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.dir_pos_examples = os.path.join(self.base_dir, 'antrenare', 'binary', 'positive')
        self.dir_neg_examples = os.path.join(self.base_dir, 'antrenare', 'binary', 'negative')
        self.dir_test_examples = os.path.join(self.base_dir, 'testare')
        self.path_annotations = os.path.join(self.base_dir, 'validare', 'task1_gt_validare.txt')
        self.dir_save_files = os.path.join(self.base_dir, 'hog_run_file')

        if not os.path.exists(self.dir_save_files):
            os.makedirs(self.dir_save_files)
            print('directory created: {} '.format(self.dir_save_files))
        else:
            print('directory {} exists '.format(self.dir_save_files))

        self.dim_window = 36
        self.dim_hog_cell = 6
        self.dim_descriptor_cell = 36
        self.overlap = 0.3
        self.number_positive_examples = 6713
        self.number_negative_examples = 10000
        self.has_annotations = False
        self.threshold = 0
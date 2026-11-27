import sys
sys.path.append("./python")
sys.path.append("./apps")

import os
import pickle
from pathlib import Path
from typing import Iterator, Optional, List, Sized, Union, Iterable, Any
from ..data_basic import Dataset
# from ...backend_selection import array_api, BACKEND
# from ...autograd import NDArray, Op
# import needle as ndl
import numpy as np


class CIFAR10Dataset(Dataset):
    def __init__(
        self,
        base_folder: str,
        train: bool,
        p: Optional[int] = 0.5,
        transforms: Optional[List] = None
    ):
        """
        Parameters:
        base_folder - cifar-10-batches-py folder filepath
        train - bool, if True load training dataset, else load test dataset
        Divide pixel values by 255. so that images are in 0-1 range.
        p - ?
        transforms - transformations

        Pickle info (from https://cave.cs.toronto.edu/kriz/cifar.html):
            The archive contains the files data_batch_1, data_batch_2, ..., data_batch_5, as well as test_batch. Each of these files is a Python "pickled" object produced with cPickle.

            Loaded in this way, each of the batch files contains a dictionary with the following elements:
            data -- a 10000x3072 numpy array of uint8s. Each row of the array stores a 32x32 colour image. 
                    The first 1024 entries contain the red channel values, the next 1024 the green, 
                    and the final 1024 the blue. The image is stored in row-major order, so that 
                    the first 32 entries of the array are the red channel values of the first row of the image.
            labels -- a list of 10000 numbers in the range 0-9. The number at index i indicates the label 
                    of the ith image in the array data.

            The dataset contains another file, called batches.meta. It too contains a Python dictionary object. 
                It has the following entries:
                    label_names -- a 10-element list which gives meaningful names to the numeric labels in the labels array described above. 
                    For example, label_names[0] == "airplane", label_names[1] == "automobile", etc.
        """
        ### BEGIN YOUR SOLUTION
        images_result = []
        labels_result = []
        train_filename_pattern = "data_batch_*"
        test_filename_pattern = "test_batch"

        for file_path in sorted(Path(base_folder).glob(train_filename_pattern if train else test_filename_pattern)):
            if file_path.is_file():
                current_data = self.unpickle(file=file_path)
                images_raw = current_data[b"data"]
                images = images_raw / 255.0
                labels = current_data[b"labels"]
                images_result.append(images)
                labels_result.append(labels)
        
        self.images = np.concatenate(images_result)
        self.labels = np.concatenate(labels_result)
        self.transforms = transforms
        self.p = p
        # label_filename=os.path.join(base_folder, "batches.meta")
        ### END YOUR SOLUTION

    def __getitem__(self, index) -> object:
        """
        Returns the image, label at given index
        Image should be of shape (3, 32, 32)
        """
        ### BEGIN YOUR SOLUTION
        raw_image = self.images[index]  # obtain row with image data
        standard_shape = (3, 32, 32)
        batch_dim = raw_image.shape[:-1]
        transformed = raw_image.reshape(*batch_dim, *standard_shape)
        if self.transforms is not None:
            for transformation in self.transforms:
                transformed = transformation(transformed)
        return (transformed, self.labels[index])
        ### END YOUR SOLUTION

    def __len__(self) -> int:
        """
        Returns the total number of examples in the dataset
        """
        ### BEGIN YOUR SOLUTION
        return len(self.labels)
        ### END YOUR SOLUTION

    # helpers
    def unpickle(self, file):
        with open(file, 'rb') as fo:
            dict = pickle.load(fo, encoding='bytes')
        return dict
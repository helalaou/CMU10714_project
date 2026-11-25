from typing import List, Optional
from ..data_basic import Dataset
import numpy as np
import struct
import gzip
from decimal import Decimal, getcontext

class MNISTDataset(Dataset):
    def __init__(
        self,
        image_filename: str,
        label_filename: str,
        transforms: Optional[List] = None,
    ):
        ### BEGIN YOUR SOLUTION
        images, labels = parse_mnist(image_filename=image_filename, label_filename=label_filename)
        self.images = images
        self.labels = labels
        self.transforms = transforms
        ### END YOUR SOLUTION

    def __getitem__(self, index) -> object:
        ### BEGIN YOUR SOLUTION
        raw_image = self.images[index]
        standard_shape = (28, 28, 1)
        batch_dim = raw_image.shape[:-1]
        transformed = raw_image.reshape(*batch_dim, *standard_shape)
        if self.transforms is not None:
            for transformation in self.transforms:
                transformed = transformation(transformed)
        return (transformed, self.labels[index])
        ### END YOUR SOLUTION

    def __len__(self) -> int:
        ### BEGIN YOUR SOLUTION
        return len(self.labels)
        ### END YOUR SOLUTION


def parse_mnist(image_filename, label_filename):
    """ Read an images and labels file in MNIST format.  See this page:
    http://yann.lecun.com/exdb/mnist/ for a description of the file format.

    Args:
        image_filename (str): name of gzipped images file in MNIST format
        label_filename (str): name of gzipped labels file in MNIST format

    Returns:
        Tuple (X,y):
            X (numpy.ndarray[np.float32]): 2D numpy array containing the loaded 
                data.  The dimensionality of the data should be 
                (num_examples x input_dim) where 'input_dim' is the full 
                dimension of the data, e.g., since MNIST images are 28x28, it 
                will be 784.  Values should be of type np.float32, and the data 
                should be normalized to have a minimum value of 0.0 and a 
                maximum value of 1.0 (i.e., scale original values of 0 to 0.0 
                and 255 to 1.0).

            y (numpy.ndarray[dtype=np.uint8]): 1D numpy array containing the
                labels of the examples.  Values should be of type np.uint8 and
                for MNIST will contain the values 0-9.
    """
    ### BEGIN YOUR CODE
    unpack_format = ">B"  # Big-endian unsigned 1-byte int
    chunk_size = struct.calcsize(unpack_format)
    MNIST_IMAGE_FULL_DIM = 784

    getcontext().prec = 128

    # Images   
    with gzip.open(filename=image_filename, mode="rb") as images_buffer:
        # Metadata
        ## (technically, we would check the data type, but for MNIST we know from the docs that it is an unsigned 1 byte int)
        magic_number_chunk = images_buffer.read(size=(chunk_size * 4))
        # Determine the number of images
        count_chunk = images_buffer.read(size=(chunk_size * 4))
        num_examples = struct.unpack(">I", count_chunk)[0]  # note that this should have no keyword arguments
        # Skip past row and col counts
        row_count = images_buffer.read(size=(chunk_size * 4))
        col_count = images_buffer.read(size=(chunk_size * 4))
        # Instantiate the 2D numpy array with the appropriate dimensions
        X = np.zeros(shape=(num_examples, MNIST_IMAGE_FULL_DIM), dtype=np.float32)
        X_raw = np.zeros(shape=(num_examples, MNIST_IMAGE_FULL_DIM), dtype=np.uint8)

        # Images Data
        data_chunk_num = 0
        current_data_chunk = images_buffer.read(size=chunk_size)
        # print(current_data_chunk)
        while current_data_chunk != b'' \
                and current_data_chunk is not None \
                and data_chunk_num < num_examples * MNIST_IMAGE_FULL_DIM:  # a pixel exists
            # and len(current_data_chunk) == chunk_size \
            current_pixel = struct.unpack(unpack_format, current_data_chunk)[0]
            # normalized = Decimal(current_pixel) / Decimal('255.0')
            # print(normalized)
            image_index = data_chunk_num // MNIST_IMAGE_FULL_DIM
            dimension_index = data_chunk_num % MNIST_IMAGE_FULL_DIM
            # X[image_index][dimension_index] = normalized
            X_raw[image_index][dimension_index] = current_pixel

            # go to the next pixel/chunk
            current_data_chunk = images_buffer.read(size=chunk_size)
            data_chunk_num += 1

        X_precise = X_raw.astype(Decimal) / Decimal('255.0')
        X = X_precise.astype(np.float32)
        # print(X_raw)

    # Labels
    with gzip.open(filename=label_filename, mode="rb") as labels_buffer:
        # Metadata
        ## (technically, we would check the data type, but for MNIST we know from the docs that it is an unsigned 1 byte int)
        current_data_chunk = labels_buffer.read(size=chunk_size)
        for byte_number in range(3):
            current_data_chunk = labels_buffer.read(size=chunk_size)
        # Determine the number of labels (should match the number of images)
        count_chunk = labels_buffer.read(chunk_size * 4)
        num_labels = struct.unpack(">I", count_chunk)[0]
        # Instantiate the 1D numpy array for the labels
        y = np.zeros(num_labels, dtype=np.uint8)

        # Labels Data
        data_chunk_num = 0
        current_data_chunk = labels_buffer.read(size=chunk_size)
        while current_data_chunk != b'' \
                and current_data_chunk is not None \
                and data_chunk_num < num_labels: # a label (0-9) exists
            # and len(current_data_chunk) == chunk_size \
            current_label = struct.unpack(unpack_format, current_data_chunk)[0]
            y[data_chunk_num] = current_label
            # print(current_label)

            # go to the next label/chunk
            current_data_chunk = labels_buffer.read(size=chunk_size)
            data_chunk_num += 1

    return (X, y)
    ### END YOUR CODE
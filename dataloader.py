import numpy as np
import matplotlib.pyplot as plt
import urllib.request
import os


class MNISTLoader:
    def __init__(self, download_dir="data"):
        self.download_dir = download_dir
        os.makedirs(download_dir, exist_ok=True)
        self.path = os.path.join(download_dir, "mnist.npz")
        self._load_data()
        self._preprocess()

        self.num_train = self.X_train.shape[0]
        self.indices = np.arange(self.num_train)
        np.random.shuffle(self.indices)  # 先打乱一次
        self.cursor = 0  # 指针归零

        print(f"Data loading completed! Training set: {self.X_train.shape}, Testing set: {self.X_test.shape}")

    def _load_data(self):

        if not os.path.exists(self.path):
            url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
            print(f"Downloading ({url})...")
            urllib.request.urlretrieve(url, self.path)

        with np.load(self.path) as f:
            self.x_train_raw, self.y_train_raw = f['x_train'], f['y_train']
            self.x_test_raw, self.y_test_raw = f['x_test'], f['y_test']

    def _preprocess(self):
        # Flatten: (N, 28, 28) -> (N, 784)
        # Normalize: 0-255 -> 0-1
        self.X_train = self.x_train_raw.reshape(self.x_train_raw.shape[0], -1) / 255.0
        self.X_test = self.x_test_raw.reshape(self.x_test_raw.shape[0], -1) / 255.0

        # One-Hot Encoding
        self.Y_train = self._one_hot(self.y_train_raw)
        self.Y_test = self._one_hot(self.y_test_raw)

    def _one_hot(self, y, classes=10):
        return np.eye(classes)[y]

    def get_batch(self, batch_size=64):
        # 如果当前指针 + batch_size 超过了数据总量，说明这个 Epoch 跑完了
        if self.cursor + batch_size > self.num_train:
            np.random.shuffle(self.indices)
            self.cursor = 0
        batch_idx = self.indices[self.cursor: self.cursor + batch_size]
        self.cursor += batch_size

        return self.X_train[batch_idx], self.Y_train[batch_idx]

    def show_sample(self, index=0):
        plt.figure(figsize=(2, 2))
        plt.imshow(self.x_train_raw[index], cmap='gray')
        plt.title(f"Label: {self.y_train_raw[index]}")
        plt.axis('off')
        plt.show()


if __name__ == "__main__":

    dataset = MNISTLoader()

    batch_x, batch_y = dataset.get_batch(batch_size=10)
    print(f"\nBatch X shape: {batch_x.shape}")
    print(f"Batch Y shape: {batch_y.shape}")

    dataset.show_sample(5)
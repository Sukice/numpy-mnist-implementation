import os

import numpy as np


class DeepNeuralNetwork:
    def __init__(self, layers=[784, 256, 128, 10], lr=0.1):
        self.lr = lr

        self.params = {
            'W1': np.random.randn(layers[0], layers[1]) * np.sqrt(2. / layers[0]),
            'b1': np.zeros((1, layers[1])),
            'W2': np.random.randn(layers[1], layers[2]) * np.sqrt(2. / layers[1]),
            'b2': np.zeros((1, layers[2])),
            'W3': np.random.randn(layers[2], layers[3]) * 0.01,
            'b3': np.zeros((1, layers[3]))
        }

    def _relu(self, x):
        return np.maximum(0, x)

    def _relu_derivative(self, x):
        return (x > 0).astype(float)

    def _softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    def forward(self, X):
        p = self.params
        # Layer 1
        self.z1 = np.dot(X, p['W1']) + p['b1']
        self.a1 = self._relu(self.z1)

        # Layer 2
        self.z2 = np.dot(self.a1, p['W2']) + p['b2']
        self.a2 = self._relu(self.z2)

        # Layer 3
        self.z3 = np.dot(self.a2, p['W3']) + p['b3']
        self.probs = self._softmax(self.z3)
        return self.probs

    def backward(self, X, Y):
        m = X.shape[0]
        p = self.params

        # 输出层梯度
        dz3 = self.probs - Y  # Cross-entropy + Softmax
        dW3 = np.dot(self.a2.T, dz3) / m
        db3 = np.sum(dz3, axis=0, keepdims=True) / m

        # 隐藏层 2 梯度
        da2 = np.dot(dz3, p['W3'].T)
        dz2 = da2 * self._relu_derivative(self.z2)
        dW2 = np.dot(self.a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        # 隐藏层 1 梯度
        da1 = np.dot(dz2, p['W2'].T)
        dz1 = da1 * self._relu_derivative(self.z1)
        dW1 = np.dot(X.T, dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        # 参数更新
        p['W3'] -= self.lr * dW3
        p['b3'] -= self.lr * db3
        p['W2'] -= self.lr * dW2
        p['b2'] -= self.lr * db2
        p['W1'] -= self.lr * dW1
        p['b1'] -= self.lr * db1

    def compute_accuracy(self, X, Y):
        # 辅助函数：计算准确率
        probs = self.forward(X)
        predictions = np.argmax(probs, axis=1)
        labels = np.argmax(Y, axis=1)
        return np.mean(predictions == labels)

    def save_model(self, file_path="checkpoint/model_latest.npz", **kwargs):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        save_dict = self.params.copy()
        save_dict.update(kwargs)
        np.savez(file_path, **save_dict)

    def load_model(self, file_path="checkpoint/model_latest.npz"):
        if not os.path.exists(file_path):
            print(f"[Checkpoint] Not found {file_path}. Start from scratch")
            return False, {}

        try:
            data = np.load(file_path)

            # 加载权重
            for key in self.params.keys():
                if key in data:
                    self.params[key] = data[key]

            # 提取元数据
            metadata = {}
            if 'step' in data:
                metadata['step'] = int(data['step'])
            if 'best_acc' in data:
                metadata['best_acc'] = float(data['best_acc'])

            print(f"[Checkpoint] Load: {file_path}")
            if metadata:
                print(f"Recover: Step={metadata.get('step')}, Best Acc={metadata.get('best_acc', 0):.2%}")

            return True, metadata

        except Exception as e:
            print(f"[Error] {e}")
            return False, {}

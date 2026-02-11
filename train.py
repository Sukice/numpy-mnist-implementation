import numpy as np
import os

from dataloader import MNISTLoader
from model import DeepNeuralNetwork

if __name__ == "__main__":

    os.makedirs("checkpoint", exist_ok=True)
    dataset = MNISTLoader()
    model = DeepNeuralNetwork(layers=[784, 256, 128, 10], lr=0.1)

    TOTAL_EPOCHS = 10  # 总共想跑多少轮
    BATCH_SIZE = 64  # 每一批的大小

    STEPS_PER_EPOCH = dataset.num_train // BATCH_SIZE

    save_path_latest = "checkpoint/model_latest.npz"
    save_path_best = "checkpoint/model_best.npz"

    start_epoch = 0
    best_acc = 0.0

    success, metadata = model.load_model(save_path_latest)

    if success:
        last_finished_epoch = int(metadata.get('epoch', -1))
        start_epoch = last_finished_epoch + 1
        best_acc = float(metadata.get('best_acc', 0.0))

        print(f"Recover from: Epoch {last_finished_epoch + 1} (Accuracy: {best_acc * 100:.2f}%)")
    else:
        print("Start from scratch")

    for epoch in range(start_epoch, TOTAL_EPOCHS):

        print(f"\nEpoch {epoch + 1} / {TOTAL_EPOCHS}")

        epoch_loss = []
        for step in range(STEPS_PER_EPOCH):
            # 获取数据
            bx, by = dataset.get_batch(BATCH_SIZE)

            probs = model.forward(bx)
            model.backward(bx, by)

            loss = -np.mean(np.sum(by * np.log(probs + 1e-8), axis=1))
            epoch_loss.append(loss)

            if step % 50 == 0:
                print(f"\rProcess: {step}/{STEPS_PER_EPOCH} steps | Loss: {loss:.4f}", end="\r")

        avg_loss = np.mean(epoch_loss)
        test_acc = model.compute_accuracy(dataset.X_test, dataset.Y_test)
        print(f"Epoch {epoch + 1} finished | Average Loss: {avg_loss:.4f} | Accuracy: {test_acc * 100:.2f}%")

        model.save_model(save_path_latest, epoch=epoch, best_acc=best_acc)

        if test_acc > best_acc:
            print(f"Accuracy: {best_acc * 100:.2f}% -> {test_acc * 100:.2f}%")
            best_acc = test_acc
            model.save_model(save_path_best, epoch=epoch, best_acc=best_acc)
        else:
            print(f"Lower than the best accuracy: {best_acc * 100:.2f}%)")

    print("\nAll training task completed!")
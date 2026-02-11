import tkinter as tk
from tkinter import messagebox
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import os

from model import DeepNeuralNetwork


class DigitRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("手写数字识别器")
        self.root.geometry("600x400")
        self.root.resizable(False, False)

        self.model = DeepNeuralNetwork(layers=[784, 256, 128, 10])
        model_path = "checkpoint/model_best.npz"

        if os.path.exists(model_path):
            success, meta = self.model.load_model(model_path)
            if not success:
                messagebox.showerror("错误", "模型加载失败")
        else:
            messagebox.showwarning("警告", f"找不到 {model_path}，请先运行训练脚本！")


        self.canvas_width = 280
        self.canvas_height = 280
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.brush_size = 25

        self._setup_ui()

    def _setup_ui(self):

        left_frame = tk.Frame(self.root, width=300, height=400, bg="#f0f0f0")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(left_frame, text="Write here", bg="#f0f0f0", font=("Arial", 12)).pack(pady=10)

        self.canvas = tk.Canvas(left_frame, width=self.canvas_width, height=self.canvas_height, bg="black",
                                cursor="cross")
        self.canvas.pack(pady=5)

        self.canvas.bind("<B1-Motion>", self.paint)  # 拖动绘图
        self.canvas.bind("<ButtonRelease-1>", self.predict)  # 松开鼠标自动预测

        btn_clear = tk.Button(left_frame, text="Clear", command=self.clear_canvas,
                              bg="#ffdddd", font=("Arial", 10, "bold"), width=20)
        btn_clear.pack(pady=10)

        right_frame = tk.Frame(self.root, width=300, height=400, bg="white")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        tk.Label(right_frame, text="Predict result", bg="white", font=("Arial", 14, "bold")).pack(pady=20)

        self.lbl_result = tk.Label(right_frame, text="?", bg="white", font=("Arial", 80, "bold"), fg="#333")
        self.lbl_result.pack(pady=10)

        self.lbl_probs = tk.Label(right_frame, text="Waiting...", bg="white", font=("Courier New", 12),
                                  justify=tk.LEFT)
        self.lbl_probs.pack(pady=20)

    def paint(self, event):
        """处理绘图事件"""
        x1, y1 = (event.x - self.brush_size), (event.y - self.brush_size)
        x2, y2 = (event.x + self.brush_size), (event.y + self.brush_size)

        self.canvas.create_oval(x1, y1, x2, y2, fill="white", outline="white")

        self.draw.ellipse([x1, y1, x2, y2], fill=255, outline=255)

    def clear_canvas(self):
        """清空画板"""
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.lbl_result.config(text="?")
        self.lbl_probs.config(text="Waiting...")

    def _center_image(self, img):

        bbox = img.getbbox()

        if bbox is None:
            return img

        cropped = img.crop(bbox)
        new_img = Image.new("L", (28, 28), 0)
        target_size = 20

        width, height = cropped.size

        if width > height:
            ratio = target_size / width
            new_w = target_size
            new_h = int(height * ratio)
        else:
            ratio = target_size / height
            new_h = target_size
            new_w = int(width * ratio)

        cropped_resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2

        new_img.paste(cropped_resized, (paste_x, paste_y))

        return new_img

    def predict(self, event=None):

        temp_img = self.image.resize((28, 28), Image.Resampling.LANCZOS)

        final_img = self._center_image(temp_img)

        final_img.save("debug_input.png")

        img_array = np.array(final_img)

        input_data = img_array.reshape(1, -1) / 255.0

        probs = self.model.forward(input_data)[0]

        top_indices = np.argsort(probs)[::-1][:3]

        top1_digit = top_indices[0]
        self.lbl_result.config(text=str(top1_digit))

        prob_text = "Top 3 :\n----------------\n"
        for idx in top_indices:
            score = probs[idx] * 100
            prob_text += f"{idx}: {score:6.2f}%\n"

        self.lbl_probs.config(text=prob_text)


if __name__ == "__main__":
    root = tk.Tk()
    app = DigitRecognizerApp(root)
    root.mainloop()
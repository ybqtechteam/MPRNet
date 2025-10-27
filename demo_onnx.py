import onnxruntime as ort
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps
import os
from skimage import img_as_ubyte
from natsort import natsorted
from glob import glob
import cv2
import argparse
import numpy as np
import time

parser = argparse.ArgumentParser(description='Demo MPRNet ONNX')
parser.add_argument('--input_dir', default='./samples/input/', type=str, help='Input images')
parser.add_argument('--result_dir', default='./samples/output/', type=str, help='Directory for results')
parser.add_argument('--task', required=True, type=str, help='Task to run', choices=['Deblurring', 'Denoising', 'Deraining'])

args = parser.parse_args()

def save_img(filepath, img):
    cv2.imwrite(filepath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

task = args.task
inp_dir = args.input_dir
out_dir = args.result_dir
onnx_model_path = "MPRNet.onnx"

os.makedirs(out_dir, exist_ok=True)

files = natsorted(
    glob(os.path.join(inp_dir, '*.jpg')) +
    glob(os.path.join(inp_dir, '*.JPG')) +
    glob(os.path.join(inp_dir, '*.png')) +
    glob(os.path.join(inp_dir, '*.PNG')) +
    glob(os.path.join(inp_dir, '*.jpeg'))
)

if len(files) == 0:
    raise Exception(f"No files found at {inp_dir}")

print("ORT device:", ort.get_device())
print("Available providers:", ort.get_available_providers())
print("Default providers:", ort.get_available_providers())

# 🔥 Initialize ONNX runtime session with GPU
providers = ['CPUExecutionProvider']  # fallback: 'CPUExecutionProvider'
print("🔧 Initializing ONNX Runtime session (GPU mode)...")
session = ort.InferenceSession(onnx_model_path, providers=providers)
print(f"✅ Using providers: {session.get_providers()}")

input_name = session.get_inputs()[0].name
img_multiple_of = 8

times = []

for file_ in files:
    print(f"Processing {file_}...")
    img = Image.open(file_).convert('RGB')
    img = ImageOps.exif_transpose(img)
    img = img.resize((640, 480), Image.BICUBIC)
    input_ = TF.to_tensor(img).unsqueeze(0).numpy().astype(np.float32)

    # 🔹 Misuriamo il tempo di inferenza
    start_time = time.time()
    restored = session.run(None, {input_name: input_})[0]
    end_time = time.time()

    inference_time = end_time - start_time
    times.append(inference_time)
    print(f"⏱ Inference time: {inference_time:.4f} s")

    # Convert to HWC uint8
    restored = np.transpose(restored, (0, 2, 3, 1))
    restored = np.clip(restored, 0, 1)
    restored = img_as_ubyte(restored[0])

    f = os.path.splitext(os.path.split(file_)[-1])[0]
    save_img(os.path.join(out_dir, f + '.png'), restored)

# 🔹 Calcolo tempo medio se ci sono più immagini
if len(times) > 1:
    avg_time = sum(times) / len(times)
    print(f"⏱ Average inference time per image: {avg_time:.4f} s")

print(f"🎉 Files saved at {out_dir}")

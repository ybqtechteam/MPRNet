import torch
from runpy import run_path
import os
from collections import OrderedDict

def load_checkpoint(model, weights):
    checkpoint = torch.load(weights)
    try:
        model.load_state_dict(checkpoint["state_dict"])
    except:
        state_dict = checkpoint["state_dict"]
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] # remove `module.`
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict)

task    = "Deblurring"
# Load corresponding model architecture and weights
load_file = run_path(os.path.join(task, "MPRNet.py"))
model = load_file['MPRNet']()

weights = os.path.join(task, "pretrained_models", "model_"+task.lower()+".pth")
load_checkpoint(model, weights)
model = model.cpu()
model.eval()

# Dummy input: immagine
dummy_input = torch.rand(1, 3, 480, 640, dtype=torch.float32)
dummy_input = dummy_input.cpu()


# Esporta in ONNX
torch.onnx.export(
    model,
    dummy_input,
    "DPIR.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=11,
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    }
)

print("✅ Modello esportato correttamente in DPIR.onnx")

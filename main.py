from PIL import Image
import requests
from transformers import AutoProcessor, AutoModel
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

model = AutoModel.from_pretrained(
    "google/siglip-so400m-patch14-384"
).to(device).eval()
processor = AutoProcessor.from_pretrained(
    "google/siglip-so400m-patch14-384"
)

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

texts = ["cats", "a photo of 2 dogs"]
inputs = processor(
    text=texts,
    images=image,
    padding="max_length",
    return_tensors="pt"
).to(device) 

with torch.no_grad():
    outputs = model(**inputs)

logits_per_image = outputs.logits_per_image 
probs = torch.softmax(logits_per_image, dim=1)  

for i, text in enumerate(texts):
    print(f"{probs[0][i]:.1%} that image 0 is '{text}'")

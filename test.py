import torch
import os
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import cv2

model = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
model.classifier = torch.nn.Identity()
model.eval()
images = os.listdir("images/memes")

image = Image.open("images/memes/dicap.jpg")
image = image.resize((224, 224))
transform = transforms.ToTensor()
image = transform(image)
emb = model(image.unsqueeze(0))
print(emb.shape) 

cap = cv2.VideoCapture

while True:
    _, frame = cap.read()

    cv2.imshow("frame", frame)

    if cv2.waitKey(1) == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
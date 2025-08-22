import os
from transformers import CLIPModel

model_dir = './clip-vit-base-patch32'

if not os.path.exists(model_dir):
    os.makedirs(model_dir)

model = CLIPModel.from_pretrained('openai/clip-vit-base-patch32')

for name, param in model.named_parameters():
    if not param.is_contiguous():
        print(f"Making tensor {name} contiguous.")
        param.data = param.contiguous()

model.save_pretrained(model_dir)

print(f"Model downloaded and saved to {model_dir}")

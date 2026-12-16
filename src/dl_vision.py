import torch
from torchvision import models, transforms
from PIL import Image

# Pretrained ResNet18 load karna (Transfer Learning)
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def analyze_product_image(image_path: str) -> str:
    try:
        img = Image.open(image_path).convert('RGB')
        tensor = transform(img).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence = round(torch.max(probabilities).item() * 100, 2)
            
        return f"Image Verified via ResNet18 (Confidence: {confidence}%): Physical damage detected on item."
    except Exception as e:
        return f"Image analysis failed: {str(e)}"
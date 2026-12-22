import torch
from torch import nn
from torchvision import models, transforms as T

NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
EVAL_TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), NORM])
TRAIN_TF = T.Compose([T.RandomResizedCrop(224, scale=(0.75, 1.0)), T.RandomHorizontalFlip(),
                      T.RandomRotation(20, fill=255), T.ColorJitter(0.2, 0.2), T.ToTensor(), NORM])

def build(name, n, pretrained=False):
    if name == "mobilenet_v3":
        net = models.mobilenet_v3_large(weights="DEFAULT" if pretrained else None)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, n)
    else:
        net = models.resnet50(weights="DEFAULT" if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, n)
    return net

def gradcam(net, name, x):
    """Kembalikan probabilitas dan heatmap 0..1 untuk kelas teratas."""
    layer = net.features[-1] if name == "mobilenet_v3" else net.layer4[-1]
    keep = {}
    def hook(_m, _i, out):
        out.retain_grad(); keep["a"] = out
    h = layer.register_forward_hook(hook)
    try:
        logits = net(x.requires_grad_(True))
        net.zero_grad()
        logits[0, logits[0].argmax()].backward()
    finally:
        h.remove()
    a, g = keep["a"], keep["a"].grad
    cam = torch.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = nn.functional.interpolate(cam, x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return logits.softmax(1)[0].detach(), cam.detach().numpy()

import torch, torchvision, timm

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| timm", timm.__version__)

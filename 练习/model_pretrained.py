import torch
import torchvision
from torch import nn
torch.hub.set_dir("./models")
#train_data=torchvision.datasets.ImageNet("./data_image_net",split='train',transform=torchvision.transforms.ToTensor(),download=True)
vgg16_false=torchvision.models.vgg16(weights=None)
vgg16_True=torchvision.models.vgg16( weights="DEFAULT")
print(vgg16_True.parameters)
train_data=torchvision.datasets.CIFAR10("./dataset",train=True,transform=torchvision.transforms.ToTensor(),download=True)

vgg16_True.classifier.add_module("add_liner",nn.Linear(1000,10))
vgg16_false.classifier[6]=nn.Linear(4096,10)
print(vgg16_false)


import torch
import torchvision
from torch import nn
model=torch.load("vgg16_method1.pth")

vgg16=torchvision.models.vgg16(weights=None)
vgg16.load_state_dict(torch.load("vgg16_method2.pth"))
#model=torch.load("vgg16_method2.pth")



class MyModel(nn.Module):
    def __init__(self):
        super(MyModel,self).__init__()
        self.conv1=nn.Conv2d(in_channels=3,out_channels=6,kernel_size=3,stride=1,padding=0)
        
    def forward(self,x):
        x=self.conv1(x)
        return x

model=torch.load("model_method1.pth")
print(model)
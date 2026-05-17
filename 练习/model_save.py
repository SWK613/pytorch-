import torch
import torchvision
from torch import nn
#torch.hub.set_dir("./models")
vgg16=torchvision.models.vgg16(weights=None)
torch.save(vgg16,"vgg16_method1.pth")

torch.save(vgg16.state_dict(),"vgg16_method2.pth")


class MyModel(nn.Module):
    def __init__(self):
        super(MyModel,self).__init__()
        self.conv1=nn.Conv2d(in_channels=3,out_channels=6,kernel_size=3,stride=1,padding=0)
        
    def forward(self,x):
        x=self.conv1(x)
        return x
    
model=MyModel()
torch.save(model,"model_method1.pth")
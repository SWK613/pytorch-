import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

dataset=torchvision.datasets.CIFAR10(root="./dataset",train=False,transform=torchvision.transforms.ToTensor(),download=True)    
dataloader=DataLoader(dataset,batch_size=64,drop_last=True)



class MyModel(nn.Module):
    def __init__(self):
        super(MyModel,self).__init__()
        self.linear=nn.Linear(196608,10)

    def forward(self,x):
        x=self.linear(x)
        return x
    

layer = nn.Linear(4, 5)
print(layer.weight.shape)
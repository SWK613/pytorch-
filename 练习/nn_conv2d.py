import torch
import torchvision
from torch.utils.data import DataLoader

from torch.utils.tensorboard import SummaryWriter
from torch import nn

dataset=torchvision.datasets.CIFAR10(root="./dataset",train=False,transform=torchvision.transforms.ToTensor(),download=True)
dataloader=DataLoader(dataset,batch_size=64)

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel,self).__init__()
        self.conv1=nn.Conv2d(in_channels=3,out_channels=6,kernel_size=3,stride=1,padding=0)
        
    def forward(self,x):
        x=self.conv1(x)
        return x

if __name__ == '__main__':
    model=MyModel()
    writer=SummaryWriter("./log1")
    step=0
    for data in dataloader:
        imgs,targets=data
        output=model(imgs)
        print(imgs.shape)
        print(output.shape)
        writer.add_images("input",imgs,step)
        output=output.reshape(-1,3,30,30)
        writer.add_images("output",output,step)
        step+=1
    writer.close()
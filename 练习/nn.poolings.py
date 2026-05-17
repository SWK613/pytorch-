import torch
from torch import nn
import torchvision
from torch.utils.tensorboard import SummaryWriter
dataset=torchvision.datasets.CIFAR10(root="./dataset",train=False,transform=torchvision.transforms.ToTensor(),download=True)

dataloader=torch.utils.data.DataLoader(dataset,batch_size=64)

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel,self).__init__()
        self.pool1=nn.MaxPool2d(kernel_size=3,ceil_mode=False)

    def forward(self,x):
        x=self.pool1(x)
        return x
    


model=MyModel()
writer=SummaryWriter("log2")
step=0
for data in dataloader:
    imgs,targets=data
    writer.add_images("input",imgs,step)
    output=model(imgs)
    writer.add_images("output",output,step)
    step+=1
writer.close()
  
from torch import nn
import torch
from torch.utils.tensorboard import SummaryWriter
import torchvision
from torch.utils.data import DataLoader
dataset=torchvision.datasets.CIFAR10(root="./dataset",train=False,transform=torchvision.transforms.ToTensor(),download=True)
dataloader=DataLoader(dataset,batch_size=1)


class MyModel(nn.Module):
    def __init__(self):
        super(MyModel,self).__init__()
        self.model1=nn.Sequential(
            nn.Conv2d(in_channels=3,out_channels=32, kernel_size=5,stride=1,padding=2),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=32,out_channels=32, kernel_size=5,stride=1,padding=2),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=32,out_channels=64, kernel_size=5,stride=1,padding=2),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(),
            nn.Linear(1024,64),
            nn.Linear(64,10)
        )

    def forward(self,x):
        x=self.model1(x)
        return x

loss=nn.CrossEntropyLoss()
model=MyModel()
for data in dataloader:
    imgs,targets=data
    output=model(imgs)
    result=loss(output,targets)
    result.backward()
    print("第一层卷积权重梯度：", model.model1[0].weight.grad)
    print("偏置项梯度：", model.model1[0].bias.grad)
    break  # 只看一次即可

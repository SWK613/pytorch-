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
optimizer=torch.optim.SGD(model.parameters(),lr=0.01)
for epoch in range(20):
    running_loss=0.0
    for data in dataloader:
        imgs,targets=data
        output=model(imgs)
        result=loss(output,targets)
        optimizer.zero_grad()
        result.backward()
        optimizer.step()
        running_loss+=result.item()
        
    print(f"第{epoch+1}轮训练损失：{running_loss/len(dataloader)}")
        
    

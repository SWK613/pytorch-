from torch import nn
import torch
from torch.utils.tensorboard import SummaryWriter
class MyModel(nn.Module):
    def __init__(self):
        super(MyModel,self).__init__()
        self.conv1=nn.Conv2d(in_channels=3,out_channels=32, kernel_size=5,stride=1,padding=2)
        self.maxpool1=nn.MaxPool2d(kernel_size=2)
        self.conv2=nn.Conv2d(in_channels=32,out_channels=32, kernel_size=5,stride=1,padding=2)
        self.maxpool2=nn.MaxPool2d(kernel_size=2)
        self.conv3=nn.Conv2d(in_channels=32,out_channels=64, kernel_size=5,stride=1,padding=2)
        self.maxpool3=nn.MaxPool2d(kernel_size=2)
        self.flatten=nn.Flatten()
        self.linear1=nn.Linear(1024,64)
        self.linear2=nn.Linear(64,10)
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

model=MyModel()

    
print(model)
input=torch.ones((64,3,32,32))
output=model(input)
print(output.shape)
writer=SummaryWriter("./p14_tensorboard")
writer.add_graph(model,input)
writer.close()
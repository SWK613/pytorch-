from PIL import Image
import torch
import torchvision
from torch import nn
img_path='data\image.jpg'
img=Image.open(img_path)


transform=torchvision.transforms.Compose([torchvision.transforms.Resize((32,32)),
                                          torchvision.transforms.transforms.ToTensor()])

img=transform(img)
print(img.shape)
class MyModel(nn.Module):
    def __init__(self):
        super(MyModel,self).__init__()
        self.model=nn.Sequential(
            nn.Conv2d(in_channels=3,out_channels=32,kernel_size=5,stride=1,padding=2),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=32,out_channels=32,kernel_size=5,stride=1,padding=2),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=32,out_channels=64,kernel_size=5,stride=1,padding=2),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(),
            nn.Linear(in_features=1024,out_features=64),
            nn.Linear(in_features=64,out_features=10)
        )
    def forward(self,x):
        x=self.model(x)
        return x
model=MyModel()
model.load_state_dict(torch.load("model_5.pth",map_location='cuda'))
img=torch.reshape(img,(1,3,32,32))
model.eval()
with torch.no_grad():
    output=model(img)
print(output)
print(output.argmax(1))
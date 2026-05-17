import torch
import torch.nn as nn
import torch.nn.functional as F


class ModeL(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,x):
        x=x+1
        return x
    

Model=ModeL()
x=torch.tensor(1.0)
output=Model(x)
print(output)



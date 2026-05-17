import torch
from torch import nn
inputs=torch.tensor([1.0,2.0,3.0])
targets=torch.tensor([1.0,2.0,5.0])

inputs=torch.reshape(inputs,(1,1,1,1,3))
targets=torch.reshape(targets,(1,1,1,1,3))

loss=nn.L1Loss(reduction="sum")
loss_mse=nn.MSELoss(reduction="sum")
output=loss_mse(inputs,targets)
print(output)


x=torch.tensor([0.1,0.2,0.3])
y=torch.tensor([1])
x=torch.reshape(x,(1,3))

loss_cross=nn.CrossEntropyLoss()
output_cross=loss_cross(x,y)    
print(output_cross)

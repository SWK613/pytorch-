from torch.utils.tensorboard import SummaryWriter
import numpy as np
from PIL import Image



image_path=r"data\train\bees_image\16838648_415acd9e3f.jpg"
img_PIL=Image.open(image_path)
img_array=np.array(img_PIL)
writer=SummaryWriter("logs")

writer.add_image("test",img_array,2,dataformats="HWC")
for i in range(100):
    writer.add_scalar("y=2*x",2*i,i)


writer.close()


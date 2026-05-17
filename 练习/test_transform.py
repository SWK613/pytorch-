from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms


img_path=r"data\train\ants_image\0013035.jpg"
img=Image.open(img_path)

writer=SummaryWriter("logs")

tensor_trans=transforms.ToTensor()
img_tensor=tensor_trans(img)

writer.add_image("imgtensor",img_tensor)


trans_norm=transforms.Normalize([6,3,2],[9,3,5])
img_norm=trans_norm(img_tensor)
writer.add_image("img_norm",img_norm,2)



print(img.size)
trans_resize=transforms.Resize((512,512))
img_resize=trans_resize(img)
img_resize=tensor_trans(img_resize)
writer.add_image("img_resize",img_resize,0)
print(img_resize)


img_resize_2=transforms.Resize(512)
trans_compose=transforms.Compose([img_resize_2,tensor_trans])
img_resize_2=trans_compose(img)
writer.add_image("img_resize_2",img_resize_2,1)



trans_randomcrop=transforms.RandomCrop((100,200))
trans_compose_2=transforms.Compose([trans_randomcrop,tensor_trans])
for i in range(10):
    img_randomcrop=trans_compose_2(img)
    writer.add_image("img_crop",img_randomcrop,i)











writer.close()

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import imread


def step_function(x):
    return np.array(x > 0, dtype=int)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def relu(x):
    return np.maximum(0, x)


def softmax(a):
    c=np.max(a)
    exp_a=np.exp(a-c)
    sum_exp_a=np.sum(exp_a)
    y=exp_a/sum_exp_a
    return y


def numerical_diff(f,x):
    h=1e-4
    return(f(x+h)-f(x-h))/(2*h)


def function_1(x):
    return 0.01*x**2+0.1*x

def function_2(x):
    return np.sum(x**2)


def numerical_gradient(f,x):
    h=1e-4
    grad=np.zeros_like(x)
    for idx in range(x.size):
        tmp_val=x[idx]
        x[idx]=tmp_val+h
        fxh1=f(x)
        x[idx]=tmp_val-h
        fxh2=f(x)
        grad[idx]=(fxh1-fxh2)/(2*h)
        x[idx]=tmp_val
    return grad


def gradient_descent(f, init_x, lr=0.01, step_num=100):
    x = init_x

    for i in range(step_num):
        grad=numerical_gradient(f,x)
        x-=lr*grad
    return x  


def cross_entropy_error(y, t):
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)
        
    # 监督数据是one-hot-vector的情况下，转换为正确解标签的索引
    if t.size == y.size:
        t = t.argmax(axis=1)
             
    batch_size = y.shape[0]
    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size


'阶跃函数'
'''def step_function(x):
    return np.array(x > 0, dtype=int)
x=np.arange(-5.0, 5.0, 0.1)
y=step_function(x)
plt.plot(x, y)
plt.ylim(-0.1, 1.1)
plt.show()'''


'sigmoid函数'
'''def sigmoid(x):
    return 1 / (1 + np.exp(-x))
x=np.array([-1.0, 1.0, 2.0])
y=sigmoid(x)
print(y)'''


'sigmoid函数的图像'
'''x=np.arange(-5.0, 5.0, 0.1)
y=sigmoid(x)
plt.plot(x, y)
plt.ylim(-0.1, 1.1)
plt.show() '''


'ReLU函数'
'''def relu(x):
    return np.maximum(0, x)
x=np.arange(-5.0, 5.0, 0.1)
y=relu(x)
plt.plot(x, y)
plt.ylim(-0.1, 1.1)
plt.show()'''  


'矩阵乘法'
'''A=np.array([[1,2],[3,4 ]])
print(A.shape)
B=np.array([[5,6],[7,8]])
print(B.shape)
print(np.dot(A, B))
print(np.dot(B, A))'''


'矩阵乘法2X3和3X2的矩阵相乘'
'''A=np.array([[1,2,3],[4,5,6]])
print(A.shape)
B=np.array([[1,2],[3,4],[5,6]]) 
print(B.shape)
print(np.dot(A, B))'''


'神经网络的前向传播'
'''X=np.array([[1.0,0.5]])
W1=np.array([[0.1,0.3,0.5],[0.2,0.4,0.6]])  
B1=np.array([0.1,0.2,0.3]) 
A1=np.dot(X, W1)+B1
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
Z1=sigmoid(A1)
W2=np.array([[0.1,0.4],[0.2,0.5],[0.3,0.6]])
B2=np.array([0.1,0.2])  
A2=np.dot(Z1, W2)+B2
Z2=sigmoid(A2)
def identity_function(x):
    return x
W3=np.array([[0.1,0.3],[0.2,0.4]])
B3=np.array([0.1,0.2])
A3=np.dot(Z2, W3)+B3
Y=identity_function(A3)
print(Y) '''  



'将前向传播封装成函数'
'''def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def identity_function(x):
    return x

def init_network():
    network={}
    network['W1']=np.array([[0.1,0.3,0.5],[0.2,0.4,0.6]])
    network['b1']=np.array([0.1,0.2,0.3])
    network['W2']=np.array([[0.1,0.4],[0.2,0.5],[0.3,0.6]])
    network['b2']=np.array([0.1,0.2])
    network['W3']=np.array([[0.1,0.3],[0.2,0.4]])
    network['b3']=np.array([0.1,0.2])

    return network

def forward(network,x):
    W1,W2,W3=network['W1'],network['W2'],network['W3']
    b1,b2,b3=network['b1'],network['b2'],network['b3']
    a1=np.dot(x,W1)+b1
    z1=sigmoid(a1)
    a2=np.dot(z1,W2)+b2
    z2=sigmoid(a2)  
    a3=np.dot(z2,W3)+b3
    y=identity_function(a3) 

    return y

network=init_network()
x=np.array([1.0,0.5])
y=forward(network,x)
print(y)'''


'softmax函数'
'''a=np.array([0.3,2.9,4.0])
exp_a=np.exp(a)
print(exp_a)
sum_exp_a=np.sum(exp_a)
print(sum_exp_a)
'y=exp_a/sum_exp_a'
y=exp_a/sum_exp_a   
print(y)'''


'softmax函数的数值稳定性'
'''a=np.array([1010,1000,990])
exp_a=np.exp(a)
sum_exp_a=np.sum(exp_a)
y=exp_a/sum_exp_a   
print(y)
c=np.max(a)
exp_a=np.exp(a-c)   
sum_exp_a=np.sum(exp_a)
y=exp_a/sum_exp_a   
print(y)
print(np.sum(y)'''



'数值微分'
'''def numerical_diff(f,x):
    h=1e-4
    return(f(x+h)-f(x-h))/(2*h)
def function_1(x):
    return 0.01*x**2+0.1*x
x=np.arange(0.0,20.0,0.1)
y=function_1(x)
plt.plot(x, y)
plt.xlabel("x") 
plt.ylabel("f(x)")
'plt.show()'
print(numerical_diff(function_1,5))
print(numerical_diff(function_1,10))'''



'数值梯度'
'''def numerical_gradient(f,x):
    h=1e-4
    grad=np.zeros_like(x)
    for idx in range(x.size):
        tmp_val=x[idx]
        x[idx]=tmp_val+h
        fxh1=f(x)
        x[idx]=tmp_val-h
        fxh2=f(x)
        grad[idx]=(fxh1-fxh2)/(2*h)
        x[idx]=tmp_val
    return grad

print(numerical_gradient(function_2, np.array([3.0,4.0 ])))'''



'梯度下降法'
'''def gradient_descent(f, init_x, lr=0.01, step_num=100):
    x = init_x

    for i in range(step_num):
        grad=numerical_gradient(f,x)
        x-=lr*grad
    return x    
init_x=np.array([-3.0,4.0])
lr=1e-10
step_num=100
x=gradient_descent(function_2, init_x, lr=lr, step_num=step_num)
print(x)'''



'交叉熵误差'
'''class simpleNet:
    def __init__ (self):
        self.W=np.random.rand(2,3)
    
    def predict(self,x):
        return np.dot(x,self.W)
    def loss(self,x,t):
        z=self.predict(x)
        y=softmax(z)
        loss=cross_entropy_error(y,t)
        return loss

net = simpleNet()
print(net.W)    
x=np.array([0.6,0.9])
p=net.predict(x)
print(p)
t=np.array([0,0,1])
print(net.loss(x,t))'''



'乘法层'
'''class MulLayer:
    def __init__(self):
        self.x=None
        self.y=None
    def forward(self,x,y):
        self.x=x
        self.y=y
        out=x*y
        return out
    def backward(self,dout):
        dx=dout*self.y
        dy=dout*self.x
        return dx,dy
apple=100
apple_num=2
tax=1.1

#layer
mul_apple_layer=MulLayer()    
mul_tax_layer=MulLayer()

#forward
apple_price=mul_apple_layer.forward(apple,apple_num)
price=mul_tax_layer.forward(apple_price,tax)
print(price)

#backward
dprice=1
dapple_price,dtax=mul_tax_layer.backward(dprice)
dapple,dapple_num=mul_apple_layer.backward(dapple_price)

print(dapple,dapple_num,dtax)'''


'加法层和乘法层的组合'
'''class AddLayer:
    def __init__(self):
        pass

    def forward(self,x,y):
        out=x+y
        return out
    
    def backward(self,dout):
        dx=dout*1
        dy=dout*1
        return dx,dy
    
class MulLayer:
    def __init__(self):
        self.x=None
        self.y=None
    def forward(self,x,y):
        self.x=x
        self.y=y
        out=x*y
        return out
    def backward(self,dout):
        dx=dout*self.y
        dy=dout*self.x
        return dx,dy

apple=100
apple_num=2
orange=150
orange_num=3
tax=1.1


#layer
mul_apple_layer=MulLayer()
mul_orange_layer=MulLayer()
add_apple_orange_layer=AddLayer()
mul_tax_layer=MulLayer()

#forward
apple_price=mul_apple_layer.forward(apple,apple_num)
orange_price=mul_orange_layer.forward(orange,orange_num)
all_price=add_apple_orange_layer.forward(apple_price,orange_price)
price=mul_tax_layer.forward(all_price,tax)
print(price)

#backward
dprice=1
dall_price,dtax=mul_tax_layer.backward(dprice)
dapple_price,dorange_price=add_apple_orange_layer.backward(dall_price)
dapple,dapple_num=mul_apple_layer.backward(dapple_price)
dorange,dorange_num=mul_orange_layer.backward(dorange_price)

print(price)
print(dapple_num,dapple, dorange, dorange_num, dtax)'''


'ReLU层'
'''class Relu:
    def __init__(self):
        self.mask=None
    def forward(self,x):
        self.mask=x<=0
        out=x.copy()
        out[self.mask]=0
        return out
    def backward(self,dout):
        dout[self.mask]=0
        dx=dout
        return dx'''



'Sigmoid层'
'''class Sigmoid:
    def __init__(self):
        self.out=None
    def forward(self,x):
        out=1/(1+np.exp(-x))
        self.out=out
        return out
    def backward(self,dout):
        dx=dout*self.out*(1-self.out)
        return dx'''


'Affine层'
'''class Affine:
    def __init__(self,W,b):
        self.W=W
        self.b=b
        self.x=None
        self.dw=None
        self.db=None

    def forward(self,x):
        self.x=x
        out=np.dot(x,self.W)+self.b
        return out

    def backward(self,dout):
        dx=np.dot(dout,self.W.T)  
        self.dW=np.dot(self.x.T,dout)
        self.db=np.sum(dout,axis=0)
        return dx'''  



'SoftmaxWithLoss层'
'''class SoftmaxWithLoss:
    def __init__(self):
        self.loss=None
        self.y=None
        self.t=None
    
    def forward(self,x,t):
        self.t=t
        self.y=softmax(x)
        self.loss=cross_entropy_error(self.y,self.t)

        return self.loss
    
    def backward(self,dout):
        batch_size=self.t.shape[0]
        dx=(self.y-self.t)/batch_size

        return dx'''



class SGD:
    def __init__(self,lr=0.01):
        self.lr=lr

    def update(self,params,grads):
        for key in params.keys():
            params[key]-=self.le*grads[key]


class Momentum:
    def __init__(self,lr=0.01,momentum=0.9):
        self.lr=lr
        self.momentum=momentum
        self.v=None
    
    def update(self,params,grads):
        if self.v is None:
            self.v={}
            for key,val in params.items():
                self.v[key]=np.zeros_like(val)
        
        for key in params.keys():
            self.v[key]=self.momentum*self.v[key]-self.lr*grads[key]
            params[key]+=self.v[key]


class   AdaGrad:
    def __init__(self,lr=0.01):
        self.lr=lr
        self.h=None

    def update(self,params,grads):
        if self.h is None:
            self.h={}
            for key,val in params.items():
                self.h[key]=np.zeros_like(val)

            for key in params.keys():
                self.h[key]+=params[key]*params[key]
                params[key]-=self.lr*grads[key]/(np.sqrt(self.h[key])+1e-7)



'激活值分布'
'''def sigmoid(x):
    return 1 / (1 + np.exp(-x))

x=np.random.randn(1000,100)
node_num=100
hidden_layer_size=5
activations={}

for i in range(hidden_layer_size):
    if i!=0:
        x=activations[i-1]

    w=np.random.randn(node_num,node_num)*1

    z=np.dot(x,w)
    a=sigmoid(z)
    activations[i]=a

for i,a in activations.items():
    plt.subplot(1,hidden_layer_size,i+1)
    plt.title("layer"+str(i+1))
    plt.hist(a.flatten(),bins=100,range=(0,1))
plt.show()'''



class Dropout:
    def __init__(self,dropout_ratio=0.5):
        self.dropout_ratio=dropout_ratio
        self.mask=None

    def forward(self,x,train_flg=True):
        if train_flg:
            self.mask=np.random.rand(*x.shape)>self.dropout_ratio
            return x*self.mask
        else:
            return x*(1.0-self.dropout_ratio)
        
    def backward(self,dout):
        return dout*self.mask


'卷积层'
class Convolution:
    def __init__(self,W,b,stride=1,pad=0):
        self.W=W
        self.b=b
        self.stride=stride
        self.pad=pad

    def forward(self,x):
        FN,C,FH,FW=self.W.shape
        N,C,H,W=x.shape
        out_h=int(1+(H+2*self.pad-FH)/self.stride)
        out_w=int(1+(W+2*self.pad-FW)/self.stride)

        col=im2col(x,FH,FW,self.stride,self.pad)
        col_W=self.W.reshape(FN,-1).T
        out=np.dot(col,col_W)+self.b
        out=out.reshape(N,out_h,out_w,-1).transpose(0,3,1,2)

        return out
    



class pooling:
    def __init__(self,pool_h,pool_w,stride=1,pad=0):
        self.pool_h=pool_h
        self.pool_w=pool_w
        self.stride+stride
        self.pad=pad

    def forward(self,x):
        N,C,H,W=x.shape
        out_h=int(1+(H-self.pool_h)/self.stride)
        out_w=int(1+(W-self.pool_w)/self.stride)

        col=im2col(x,self.pool_h,self.pool_w,self.stride,self.pad)
        col=col.reshape(-1,self.pool_h*self.pool_w)

        out=np.max(col,axis=1)

        out=out.shape(N,out_h,out_w,C).transpose(0,3,1,2)


        return out




    

    
        



        




    









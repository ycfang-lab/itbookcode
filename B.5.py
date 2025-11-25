class Net(nn.Module):
    def __init__(self,x_dim,y_dim) :
        super((Net), self).__init__()
        self.layers = nn.Sequential(
            nn.Linear((x_dim+y_dim), 10),
            nn.ReLU(),
            nn.Linear(10, 1))

    def forward(self, x, y):
        batch_size = x.size(0)
        tiled_x = torch.cat([x, x, ], dim=0)
        idx = torch.randperm(batch_size)

        shuffled_y = y[idx]
        concat_y = torch.cat([y, shuffled_y], dim=0)
        inputs = torch.cat([tiled_x, concat_y], dim=1)
        logits = self.layers(inputs)

        pred_xy = logits[:batch_size]
        pred_x_y = logits[batch_size:]
        loss = - np.log2(np.exp(1)) * (torch.mean(pred_xy) - torch.log(torch.mean(torch.exp(pred_x_y))))
        return loss

#估计器
class Estimator():
    def __init__(self,x_dim,y_dim) -> None:
        self.net = Net(x_dim,y_dim)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.01)
        self.x_dim = x_dim
        self.y_dim = y_dim

    def backward(self,x,y):
        loss = self.net(x, y)
        self.net.zero_grad()
        loss.backward()
        self.optimizer.step()
        info = -loss.detach()
        return info
# 定义数据，初始化网络，并定义采样函数
power = 3
noise = 0.5
n_epoch = 2000
batch_size = 10000
x_dim = 5
y_dim = 3

writer = SummaryWriter('./log')
estimator = Estimator(x_dim,y_dim)

def gen_x(num, dim ,power):
    return np.random.normal(0., np.sqrt(power), [num, dim])

def gen_y(x, num, dim,noise):
    return x[:,:dim] + np.random.normal(0., np.sqrt(noise), [num, dim])

def true_mi(power, noise, dim):
    return dim * 0.5 * np.log2(1 + power/noise)

#互信息真实值
mi = true_mi(power, noise, y_dim)
print('True MI:', mi)

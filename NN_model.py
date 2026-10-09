import torch
from copy import deepcopy
from numbers import Integral
import time
import math
import numpy as np
from TopoML import version_register


class version_info(version_register):
    def __init__(self):
        super().__init__(timeversion='261006-19:26')


torch.set_default_dtype(torch.float64)  # 精度默认为double类型

def _activation_instances(acf, count, share_acf=False):
    """Copy each activation slot independently unless sharing is explicit.

    None means ELU. A module is broadcast; a list/tuple must have exactly
    count entries. share_acf=True preserves the supplied object identities,
    including partial sharing in a sequence and sharing between networks.
    Copies preserve configuration, parameters and buffers (no reinitialization).
    """
    if acf is None:
        acf = torch.nn.ELU()
    if isinstance(acf, torch.nn.Module):
        activations = [acf] * count
    elif isinstance(acf, (list, tuple)):
        if len(acf) != count:
            raise ValueError(f"acf must contain {count} modules, got {len(acf)}")
        activations = list(acf)
    else:
        raise TypeError("acf must be None, a torch.nn.Module, or a list/tuple of modules")
    if not all(isinstance(a, torch.nn.Module) for a in activations):
        raise TypeError("every acf entry must be a torch.nn.Module")
    return activations if share_acf else [deepcopy(a) for a in activations]


class MLP(torch.nn.Module):
    def __init__(self, width=2, depth=2, w_in=2, w_out=2, acf=None, layer=None, batchnorm1d=False, *, share_acf=False):
        super(MLP, self).__init__()
        if layer is None and depth >=1:
            layer = [width for i in range(depth)]
        elif layer is None and depth == 0:
            layer = [width]
        self.net1 = self._make_layer(w_in=w_in, depth=depth, acf=acf, layer=layer, batchnorm1d=batchnorm1d, share_acf=share_acf)
        self.net2 = torch.nn.Sequential(
            torch.nn.Linear(layer[-1], w_out),
        )
        if batchnorm1d:
            self.net2.append(torch.nn.BatchNorm1d(w_out, affine=False))
        print('逐层网络已创建, 宽度逐层为%s, 深度为%d, 激活函数列表为%s' % (layer, depth, acf))
        self.width = width
        self.depth = depth

    def _make_layer(self, w_in=2, depth=1, acf=None, layer=None, batchnorm1d=False, *, share_acf=False):
        count = int(depth >= 1) + len(layer) - 1
        acf = _activation_instances(acf, count, share_acf)
        layers = []
        if isinstance(acf, list) and depth >=1:
            layers = [torch.nn.Linear(w_in, layer[0]), acf[0]]
        elif depth >=1:
            layers = [torch.nn.Linear(w_in, layer[0]), acf]
        if batchnorm1d:
            layers.append(torch.nn.BatchNorm1d(layer[0], affine=False))
        for i in range(len(layer) - 1):  # 创建额外的中间层
            layers.append(torch.nn.Linear(layer[i], layer[i+1]))
            if isinstance(acf, list):
                layers.append(acf[i + 1])
            else:
                layers.append(acf)
            if batchnorm1d:
                layers.append(torch.nn.BatchNorm1d(layer[i+1], affine=False))
        return torch.nn.Sequential(*layers)

    def forward(self, x):
        x = self.net1(x)
        x = self.net2(x)
        return x

class MLPpre(MLP):
    def __init__(self, width=2, depth=2, w_in=2, w_out=2, acf=None, layer=None, *, share_acf=False):
        super(MLPpre, self).__init__(width=width, depth=depth, w_in=w_in, w_out=w_out, acf=acf, layer=layer, share_acf=share_acf)

    def forward(self, x):
        x = self.net1(x)
        return x


def tensor_select_index(trainset=None, testset=None):
    index_list = []
    _, indices = torch.sort(trainset[:, 0], dim=0, descending=False)
    trainset = trainset[indices, :]

    key_list = [k for k in range(math.floor(10 * (trainset[-1, 0] - 0.001)), math.floor(10 * (trainset[0, 0] - 0.001))-1, -1)]

    range_dict = {}
    temp = trainset.size()[0] - 1
    for key in key_list:
        for i in range(temp, -1, -1):
            if math.floor(10 * (trainset[i, 0] - 0.001)) >= key:
                range_dict['%s' % str(key)] = i
            elif math.floor(10 * (trainset[i+1, 0] - 0.001)) >= key:
                range_dict['%s' % str(key)] = i + 1
                temp = i
                break

    for i in range(testset.size()[0]):
        dif_judge = True
        key = math.floor(10 * (testset[i, 0] - 1e-5))

        if key <= key_list[-1]:
            a = 0
            b = range_dict['%s' % str(key_list[-1])]

        elif key >= key_list[0]:
            a = range_dict['%s' % str(key_list[0])]
            b = trainset.size()[0]-1

        else:
            a = range_dict['%s' % str(key-1)]
            b = range_dict['%s' % str(key+1)]

        for j in range(a, b+1, 1):
            if torch.allclose(trainset[j, :], testset[i, :], rtol=1e-5):  # 浮点数不能直接用"相等"来判断，存在浮点误差
                dif_judge = False
                print('出现相同元素')
                break
        if dif_judge:
            index_list.append(i)
        print("数据筛选进度%.2f%%" % (100 * (i+1)/testset.size()[0]))
    return index_list


class building_resblock(torch.nn.Module):
    def __init__(self, width=3, innerwidth=1, acf=None, batchnorm1d=False, *, share_acf=False):
        super(building_resblock, self).__init__()
        count = len(acf) if isinstance(acf, (list, tuple)) else 1
        if count < 1:
            raise ValueError("a residual block needs at least one activation")
        acf = _activation_instances(acf, count, share_acf)
        self.model = self._make_block(width=width, innerwidth=innerwidth, acf=acf, batchnorm1d=batchnorm1d)

    def _make_block(self, width, innerwidth, acf, batchnorm1d=False):
        layers = [torch.nn.Linear(width, innerwidth), acf[0]]
        if batchnorm1d:
            layers.append(torch.nn.BatchNorm1d(innerwidth, affine=False))

        for i in range(len(acf) - 1):  # 创建额外的中间层
            layers.append(torch.nn.Linear(innerwidth, innerwidth))
            layers.append(acf[i + 1])
            if batchnorm1d:
                layers.append(torch.nn.BatchNorm1d(innerwidth, affine=False))

        layers.append(torch.nn.Linear(innerwidth, width))
        return torch.nn.Sequential(*layers)

    def forward(self, x):
        down = x
        result = self.model(x)
        # 残差相加
        result += down
        return result


class ResNet(torch.nn.Module):
    def __init__(self, width=3, w_in=3, w_out=2, acf=None, blocknum=1, innerwidth=1, blockdepth=2, affine_layer=False, batchnorm1d=False, *, share_acf=False):
        super(ResNet, self).__init__()
        for name, value in (("blocknum", blocknum), ("blockdepth", blockdepth)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        acf = _activation_instances(acf, blocknum * blockdepth, share_acf)
        print('激活函数为:', acf)
        self.net1 = torch.nn.Sequential(
            torch.nn.Linear(w_in, width),
        )
        self.blocks = self._make_layer(width=width, acf=acf, innerwidth=innerwidth, blocknum=blocknum, blockdepth=blockdepth,
                                       affine_layer=affine_layer, batchnorm1d=batchnorm1d)
        self.net2 = torch.nn.Sequential(
            torch.nn.Linear(width, w_out),
        )
        if batchnorm1d:
            self.net2.append(torch.nn.BatchNorm1d(w_out, affine=False))

    def _make_layer(self, width, acf, blocknum=1, innerwidth=1, blockdepth=2, affine_layer=True, batchnorm1d=False):
        layers = []
        for i in range(blocknum):
            layers.append(building_resblock(width=width, innerwidth=innerwidth,
                                            acf=acf[blockdepth * i : blockdepth * (i+1)], batchnorm1d=batchnorm1d, share_acf=True))
            if affine_layer and i != blocknum-1:
                layers.append(torch.nn.Linear(width, width))
        return torch.nn.Sequential(*layers)  # 将列表解码

    def forward(self, x):
        x = self.net1(x)
        x = self.blocks(x)
        x = self.net2(x)
        return x


class HomoResNet(ResNet):
    def __init__(self, width=3, w_in=3, w_out=2, acf=None, blocknum=1, innerwidth=1, blockdepth=2, affine_layer=False, batchnorm1d=False, *, share_acf=False):
        super(HomoResNet, self).__init__(width=width, w_in=w_in, w_out=w_out, acf=acf, blocknum=blocknum, innerwidth=innerwidth,
                                         blockdepth=blockdepth, affine_layer=affine_layer, batchnorm1d=batchnorm1d, share_acf=share_acf)

    def forward(self, x):
        x = self.blocks(x)
        return x


def Net_train(Net, train_loader, temp_loss=np.inf, device='cpu', loss_fn=torch.nn.MSELoss(reduction='mean'),
              proj_fn=None, maxepoch=10, iteration = 1000000, frameduration = 1000, eps=5e-5, learn_rate_para=[1e-4, 0.5e-5],
              printstr='-', modelsavepath='-'):
    Net.to(device)
    start_time = time.time()
    assert learn_rate_para[0] - (maxepoch-1)*learn_rate_para[1]>0
    for epoch in range(maxepoch):
        learn_rate = learn_rate_para[0] - epoch * learn_rate_para[1]
        opt_s = torch.optim.Adam(params=Net.parameters(), lr=learn_rate)
        for idx, (Input, output) in enumerate(train_loader):  # 对数据集分批读取
            Input = Input.to(device)
            output = output.to(device)
            for t in range(iteration):
                if (t + 1) % frameduration == 0:
                    opt_s.zero_grad()
                    LOSS = loss_fn(Net(Input), output)
                    LOSS.backward()
                    opt_s.step()
                    if proj_fn is not None:
                        proj_fn(Net)

                    record_time = time.time()
                    remain_time = (record_time - start_time) * (
                            maxepoch * iteration - epoch * iteration - t - 1) / (epoch * iteration + t + 1)
                    m, s = divmod(remain_time, 60)
                    h, m = divmod(m, 60)
                    print(printstr, 't=', epoch * iteration + t + 1, 'loss=', LOSS.item(), 'lr=', learn_rate,
                          '进度%.2f%%' % (100 * (epoch * iteration + t + 1) / (maxepoch * iteration)),
                          '预计剩余时间%d小时%d分%.0f秒' % (h, m, s))

                else:
                    opt_s.zero_grad()
                    LOSS = loss_fn(Net(Input), output)
                    LOSS.backward()
                    opt_s.step()
                    if proj_fn is not None:
                        proj_fn(Net)

        LOSS = loss_fn(Net(Input), output)
        if LOSS.item() <= temp_loss:
            net_para = {'net': Net.state_dict()}
            torch.save(net_para, modelsavepath)
            print('当前loss为最优，loss=', LOSS.item(), '已临时储存网络配置')
            temp_loss = LOSS.item()
        elif LOSS.item() > temp_loss:
            print('当前loss较差，loss=', LOSS.item(), '最优loss=', temp_loss)

        if LOSS.item() > eps * (maxepoch - epoch) or LOSS.item() < eps:
            break

    return Net, LOSS, temp_loss


if __name__ == '__main__':
    print('最新更改日期：%s' % version_info().get_timeversion())
    print('作者：周琦')
    print('联系方式：2517036487@qq.com')
else:
    print('已导入模型', __name__)

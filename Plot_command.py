import numpy as np
import torch
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import warnings
from TopoDataSyn import version_register


class version_info(version_register):
    def __init__(self):
        super().__init__(timeversion='260424-23:16')

torch.set_default_dtype(torch.float64)  # 精度默认为double类型

def axis_visualize(ax, axisnum=2, linewidth=3, linestyle='-'):
    assert axisnum == 3 or axisnum == 2
    if axisnum >=3:
        z_bound1, z_bound2 = ax.get_zbound()
    if axisnum >=2:
        y_bound1, y_bound2 = ax.get_ybound()
    if axisnum >=1:
        x_bound1, x_bound2 = ax.get_xbound()

    if axisnum ==3:
        if x_bound1 <= 0 <= x_bound2:
            if y_bound1 <= 0 <= y_bound2:
                line_z = np.zeros([100, 3])
                line_z[:, 0] = np.zeros([100])
                line_z[:, 1] = np.zeros([100])
                line_z[:, 2] = np.linspace(z_bound1, z_bound2, 100, endpoint=True)
                ax.plot(line_z[:, 0], line_z[:, 1], line_z[:, 2], linewidth=linewidth, c='r', linestyle=linestyle, label='z-axis')
            if z_bound1 <= 0 <= z_bound2:
                line_y = np.zeros([100, 3])
                line_y[:, 0] = np.zeros([100])
                line_y[:, 1] = np.linspace(y_bound1, y_bound2, 100, endpoint=True)
                line_y[:, 2] = np.zeros([100])
                ax.plot(line_y[:, 0], line_y[:, 1], line_y[:, 2], linewidth=linewidth, c='r', linestyle=linestyle, label='y-axis')
        if y_bound1 <= 0 <= y_bound2:
            if z_bound1 <= 0 <= z_bound2:
                line_x = np.zeros([100, 3])
                line_x[:, 0] = np.linspace(x_bound1, x_bound2, 100, endpoint=True)
                line_x[:, 1] = np.zeros([100])
                line_x[:, 2] = np.zeros([100])
                ax.plot(line_x[:, 0], line_x[:, 1], line_x[:, 2], linewidth=linewidth, c='r', linestyle=linestyle, label='x-axis')

    if axisnum ==2:
        if x_bound1 <= 0 <= x_bound2:
            line_y = np.zeros([100, 2])
            line_y[:, 1] = np.linspace(y_bound1, y_bound2, 100, endpoint=True)
            ax.plot(line_y[:, 0], line_y[:, 1], linewidth=linewidth, c='r', linestyle=linestyle, label='y-axis')
        if y_bound1 <= 0 <= y_bound2:
            line_x = np.zeros([100, 2])
            line_x[:, 0] = np.linspace(x_bound1, x_bound2, 100, endpoint=True)
            ax.plot(line_x[:, 0], line_x[:, 1], linewidth=linewidth, c='r', linestyle=linestyle, label='x-axis')


def diskgif(size_option=None, iteration=100000, frameduration=1000, figdata=None, figcolor=None, output_path='./Disk.gif'):
    if size_option is None:
        size_option = [-1, 1, -5, 5, -1, 1]  # 图片大小默认值
    a1, b1, a2, b2, a3, b3 = size_option
    image_list = []
    figdata_0, figdata_1, figdata_2 = figdata
    for i in range(int(iteration / frameduration)):
        fig = plt.figure()
        ax1 = fig.add_subplot(231)
        ax1.set_xlim(a1, b1)
        ax1.set_ylim(a1, b1)
        ax1.scatter(figdata_0[i][:, 0], figdata_0[i][:, 1], s=0.5, c=figcolor, cmap=plt.cm.gist_rainbow)
        plt.title('INPUT')
        ax2 = fig.add_subplot(232, projection='3d')
        ax2.set_xlim(a2, b2)
        ax2.set_ylim(a2, b2)
        ax2.set_zlim(a2, b2)
        ax2.scatter(figdata_1[i][:, 0], figdata_1[i][:, 1], figdata_1[i][:, 2], s=0.5, c=figcolor,
                    cmap=plt.cm.gist_rainbow)
        ax3 = fig.add_subplot(234)
        ax3.set_xlim(a3, b3)
        ax3.set_ylim(a3, b3)
        ax3.scatter(figdata_2[i][:, 0], figdata_2[i][:, 1], s=0.5, c=figcolor, cmap=plt.cm.gist_rainbow)

        plt.title('itrations=%s' % (i * frameduration))
        plt.savefig('temp.png')
        image_list.append(imageio.imread('temp.png'))
        plt.close()
        imageio.mimsave(output_path, image_list, 'GIF', duration=0.25)


def Plot_mesh(net, mesh1, mesh2, linecolor='k', linewidth=0.5):
    """
    Datatype:
    net -> torch.nn
    mesh1, mesh2 -> list
    Return:
    None
    """

    for xp in mesh1:
        for j in range(len(mesh2)-1):
            P1 = net(torch.tensor([xp, mesh2[j]], dtype=torch.float64)).detach().cpu()
            P2 = net(torch.tensor([xp, mesh2[j+1]], dtype=torch.float64)).detach().cpu()
            plt.plot([P1[0], P2[0]], [P1[1], P2[1]], [P1[2], P2[2]], c=linecolor)

    for yp in mesh2:
        for i in range(len(mesh1) - 1):
            P1 = net(torch.tensor([mesh1[i], yp], dtype=torch.float64)).detach().cpu()
            P2 = net(torch.tensor([mesh1[i+1], yp], dtype=torch.float64)).detach().cpu()
            plt.plot([P1[0], P2[0]], [P1[1], P2[1]], [P1[2], P2[2]], c=linecolor)


def Plot_figdata(figdata=None, figcolor=None, save_path=['./test.png'], fig_row_col=[1, 3],
                *, axis_visible = False, cmap='viridis', figsize = (16, 10),
                dim_index=[[0, 1, 2], [0, 1, 2], [0, 1, 2]], axis_equal=True):
    # datatype: list of torch.tensor
    assert len(figdata) <= fig_row_col[0] * fig_row_col[1]
    plt.figure(figsize=figsize)
    show_index = 0
    for subfigdata in figdata:
        a, b = show_index // fig_row_col[1], show_index % fig_row_col[1]
        # 如果是1维线性数据，则扩容成2维
        if subfigdata.size()[1] == 1:
            warnings.warn('figdata is 1-dimensional')
            subfigdata = torch.cat((subfigdata, torch.zeros(subfigdata.size()[0], 1)), dim=1)

        if subfigdata.size()[1] >= 3:
            if subfigdata.size()[1] >= 4:
                warnings.warn("the dimension of figdata is over 3, only the first 3 dimensions will be plotted")
            ax = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b), projection='3d')
            ax.set_zlabel('z')
        else:
            ax = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b))

        ax.set_xlabel('x')
        ax.set_ylabel('y')
        if axis_equal:
            ax.set_aspect('equal')
        ax.set_rasterized(True)  # 将此图层栅格化
        if subfigdata.size()[1] >= 3:
            ax.scatter(subfigdata[:, dim_index[0][0]], subfigdata[:, dim_index[0][1]],
                          subfigdata[:, dim_index[0][2]], s=0.5, c=figcolor, cmap=cmap)
            if axis_visible:
                axis_visualize(ax, 3)
        else:
            ax.scatter(subfigdata[:, dim_index[0][0]], subfigdata[:, dim_index[0][1]], s=0.5, c=figcolor,
                          cmap=cmap)
            if axis_visible:
                axis_visualize(ax, 2)

        show_index += 1


    for p in save_path:
        plt.savefig('%s' % p, bbox_inches='tight', pad_inches=0.3, dpi=600)
    plt.show()


def Plot_MLP_layers(raw_net, data_in, figcolor=None, fig_row_col=[2, 4], save_path=[], layer_show=[i for i in range(3)],
                *, axis_visible = False, cmap='viridis', figsize = (16, 10),
                dim_index=[[0, 1, 2], [0, 1, 2], [0, 1, 2]], axis_equal=True):
    # 如果是1维线性数据，则扩容成2维
    if data_in.size()[1] == 1:
        warnings.warn('input data is 1-dimensional')
        pic_data_in = torch.cat((data_in, torch.zeros(data_in.size()[0], 1)), dim=1).detach().numpy()
    else:
        pic_data_in = data_in.detach().numpy()

    plt.figure(figsize=figsize)

    if data_in.size()[1] >= 3:
        if data_in.size()[1] >= 4:
            warnings.warn("the dimension of input data is over 3, only the first 3 dimensions will be plotted")
        ax_in = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (0, 0), projection='3d')
        ax_in.set_zlabel('z')
    else:
        ax_in = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (0, 0))
    ax_in.set_xlabel('x')
    ax_in.set_ylabel('y')
    if axis_equal:
        ax_in.set_aspect('equal')
    ax_in.set_rasterized(True)  # 将此图层栅格化
    ax_in.set_title('INPUT')
    if data_in.size()[1] >= 3:
        ax_in.scatter(pic_data_in[:, dim_index[0][0]], pic_data_in[:, dim_index[0][1]], pic_data_in[:, dim_index[0][2]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_in, 3)
    else:
        ax_in.scatter(pic_data_in[:, dim_index[0][0]], pic_data_in[:, dim_index[0][1]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_in, 2)

    assert 2 + len(layer_show) <= fig_row_col[0] * fig_row_col[1]

    show_index = 1
    print("\033[92m请忽略下面中间步骤的创建网络过程\033[0m")
    for l in layer_show:
        a, b = show_index // fig_row_col[1], show_index % fig_row_col[1]
        show_index += 1
        new_net = raw_net.net1[0: l+1]
        print(new_net)

        pic_data_hid = new_net(data_in).detach().numpy()

        if pic_data_hid.shape[1] >= 3:
            if pic_data_hid.shape[1] >= 4:
                warnings.warn("the dimension of hidden layer data is over 3, only the selected 3 dimensions will be plotted")
            ax_hid = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b), projection='3d')
            ax_hid.set_zlabel('z')
        else:
            ax_hid = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b))
        ax_hid.set_xlabel('x')
        ax_hid.set_ylabel('y')
        if axis_equal:
            ax_hid.set_aspect('equal')
        ax_hid.set_rasterized(True)  # 将此图层栅格化

        if pic_data_hid.shape[1] >= 3:
            ax_hid.scatter(pic_data_hid[:, dim_index[1][0]], pic_data_hid[:, dim_index[1][1]], pic_data_hid[:, dim_index[1][2]],
                           s=0.5, c=figcolor, cmap=cmap)
            if axis_visible:
                axis_visualize(ax_hid, 3)
        else:
            ax_hid.scatter(pic_data_hid[:, dim_index[1][0]], pic_data_hid[:, dim_index[1][1]], s=0.5, c=figcolor, cmap=cmap)
            if axis_visible:
                axis_visualize(ax_hid, 2)

    pic_data_out = raw_net(data_in)
    if pic_data_out.shape[1] == 1:
        warnings.warn('output data is 1-dimensional')
        pic_data_out = torch.cat((pic_data_out, torch.zeros(pic_data_out.shape[0], 1)), dim=1).detach().numpy()
    else:
        pic_data_out = pic_data_out.detach().numpy()

    a, b = show_index // fig_row_col[1], show_index % fig_row_col[1]
    if pic_data_out.shape[1] >= 3:
        if pic_data_out.shape[1] >= 4:
            warnings.warn(
                "the dimension of output data is over 3, only the selected 3 dimensions will be plotted")
        ax_out = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b), projection='3d')
        ax_out.set_zlabel('z')
    else:
        ax_out = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b))
    ax_out.set_xlabel('x')
    ax_out.set_ylabel('y')
    if axis_equal:
        ax_out.set_aspect('equal')
    ax_out.set_rasterized(True)  # 将此图层栅格化
    ax_out.set_title('OUTPUT')

    if pic_data_out.shape[1] >= 3:
        ax_out.scatter(pic_data_out[:, dim_index[2][0]], pic_data_out[:, dim_index[2][1]], pic_data_out[:, dim_index[2][2]],
                       s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_out, 3)
    else:
        ax_out.scatter(pic_data_out[:, dim_index[2][0]], pic_data_out[:, dim_index[2][1]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_out, 2)

    for p in save_path:
        plt.savefig('%s' % p, bbox_inches='tight', pad_inches=0.3, dpi=600)

    plt.show()

def Plot_MLP_singlelayer(raw_net, data_in, figcolor=None, fig_row_col=[2, 4], save_path=[], layer_show=[i for i in range(3)],
                *, axis_visible = False, cmap='viridis',
                dim_index=[[0, 1, 2], [0, 1, 2], [0, 1, 2]]):
    if data_in.size()[1] == 1:
        warnings.warn('input data is 1-dimensional')
        pic_data_in = torch.cat((data_in, torch.zeros(data_in.size()[0], 1)), dim=1).detach().numpy()
    else:
        pic_data_in = data_in.detach().numpy()

    plt.figure(figsize=(16, 10))

    if data_in.size()[1] >= 3:
        if data_in.size()[1] >= 4:
            warnings.warn("the dimension of input data is over 3, only the first 3 dimensions will be plotted")
        ax_in = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (0, 0), projection='3d')
        ax_in.set_zlabel('z')
    else:
        ax_in = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (0, 0))
    ax_in.set_xlabel('x')
    ax_in.set_ylabel('y')
    ax_in.set_aspect('equal')
    ax_in.set_rasterized(True)  # 将此图层栅格化
    ax_in.set_title('INPUT')
    if data_in.size()[1] >= 3:
        ax_in.scatter(pic_data_in[:, dim_index[0][0]], pic_data_in[:, dim_index[0][1]], pic_data_in[:, dim_index[0][2]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_in, 3)
    else:
        ax_in.scatter(pic_data_in[:, dim_index[0][0]], pic_data_in[:, dim_index[0][1]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_in, 2)

    assert 1 + len(layer_show) <= fig_row_col[0] * fig_row_col[1]

    show_index = 1

    print("\033[92m请忽略下面中间步骤的创建网络过程\033[0m")
    new_net = torch.nn.Sequential()
    print(new_net)
    for l in layer_show:
        a, b = show_index // fig_row_col[1], show_index % fig_row_col[1]
        show_index += 1
        new_net.append(raw_net.net1[l])
        print(new_net)
        pic_data_hid = new_net(data_in).detach().numpy()

        if pic_data_hid.shape[1] >= 3:
            if pic_data_hid.shape[1] >= 4:
                warnings.warn("the dimension of hidden layer data is over 3, only the selected 3 dimensions will be plotted")
            ax_hid = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b), projection='3d')
            ax_hid.set_zlabel('z')
        else:
            ax_hid = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b))
        ax_hid.set_xlabel('x')
        ax_hid.set_ylabel('y')
        ax_hid.set_aspect('equal')
        ax_hid.set_rasterized(True)  # 将此图层栅格化

        if pic_data_hid.shape[1] >= 3:
            ax_hid.scatter(pic_data_hid[:, dim_index[1][0]], pic_data_hid[:, dim_index[1][1]], pic_data_hid[:, dim_index[1][2]],
                           s=0.5, c=figcolor, cmap=cmap)
            if axis_visible:
                axis_visualize(ax_hid, 3)
        else:
            ax_hid.scatter(pic_data_hid[:, dim_index[1][0]], pic_data_hid[:, dim_index[1][1]], s=0.5, c=figcolor, cmap=cmap)
            if axis_visible:
                axis_visualize(ax_hid, 2)


    for p in save_path:
        plt.savefig('%s' % p, bbox_inches='tight', pad_inches=0.3, dpi=600)

    plt.show()


def Plot_ResNet_layers(raw_net, data_in, figcolor=None, fig_row_col=[2, 4], save_path=[], layer_show=[i for i in range(3)],
                *, axis_visible = False, cmap='viridis', figsize=(16, 10),
                dim_index=[[0, 1, 2], [0, 1, 2], [0, 1, 2]], axis_equal=True):
    # 如果是1维线性数据，则扩容成2维
    if data_in.size()[1] == 1:
        warnings.warn('input data is 1-dimensional')
        pic_data_in = torch.cat((data_in, torch.zeros(data_in.size()[0], 1)), dim=1).detach().numpy()
    else:
        pic_data_in = data_in.detach().numpy()

    plt.figure(figsize=figsize)

    if data_in.size()[1] >= 3:
        if data_in.size()[1] >= 4:
            warnings.warn("the dimension of input data is over 3, only the first 3 dimensions will be plotted")
        ax_in = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (0, 0), projection='3d')
        ax_in.set_zlabel('z')
    else:
        ax_in = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (0, 0))
    ax_in.set_xlabel('x')
    ax_in.set_ylabel('y')
    if axis_equal:
        ax_in.set_aspect('equal')
    ax_in.set_rasterized(True)  # 将此图层栅格化
    ax_in.set_title('INPUT')
    if data_in.size()[1] >= 3:
        ax_in.scatter(pic_data_in[:, dim_index[0][0]], pic_data_in[:, dim_index[0][1]], pic_data_in[:, dim_index[0][2]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_in, 3)
    else:
        ax_in.scatter(pic_data_in[:, dim_index[0][0]], pic_data_in[:, dim_index[0][1]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_in, 2)

    assert 2 + len(layer_show) <= fig_row_col[0] * fig_row_col[1]

    show_index = 1
    print("\033[92m请忽略下面中间步骤的创建网络过程\033[0m")
    for l in layer_show:
        a, b = show_index // fig_row_col[1], show_index % fig_row_col[1]
        show_index += 1
        temp_net = torch.nn.Sequential(*(list(raw_net.net1.children()) + list(raw_net.blocks.children()) +
                                         list(raw_net.net2.children())))
        new_net = temp_net[0: l+1]
        print(new_net)
        pic_data_hid = new_net(data_in).detach().numpy()

        if pic_data_hid.shape[1] >= 3:
            if pic_data_hid.shape[1] >= 4:
                warnings.warn("the dimension of hidden layer data is over 3, only the selected 3 dimensions will be plotted")
            ax_hid = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b), projection='3d')
            ax_hid.set_zlabel('z')
        else:
            ax_hid = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b))
        ax_hid.set_xlabel('x')
        ax_hid.set_ylabel('y')
        if axis_equal:
            ax_hid.set_aspect('equal')
        ax_hid.set_rasterized(True)  # 将此图层栅格化

        if pic_data_hid.shape[1] >= 3:
            ax_hid.scatter(pic_data_hid[:, dim_index[1][0]], pic_data_hid[:, dim_index[1][1]], pic_data_hid[:, dim_index[1][2]],
                           s=0.5, c=figcolor, cmap=cmap)
            if axis_visible:
                axis_visualize(ax_hid, 3)
        else:
            ax_hid.scatter(pic_data_hid[:, dim_index[1][0]], pic_data_hid[:, dim_index[1][1]], s=0.5, c=figcolor, cmap=cmap)
            if axis_visible:
                axis_visualize(ax_hid, 2)

    pic_data_out = raw_net(data_in)
    if pic_data_out.shape[1] == 1:
        warnings.warn('output data is 1-dimensional')
        pic_data_out = torch.cat((pic_data_out, torch.zeros(pic_data_out.shape[0], 1)), dim=1).detach().numpy()
    else:
        pic_data_out = pic_data_out.detach().numpy()

    a, b = show_index // fig_row_col[1], show_index % fig_row_col[1]
    if pic_data_out.shape[1] >= 3:
        if pic_data_out.shape[1] >= 4:
            warnings.warn(
                "the dimension of output data is over 3, only the selected 3 dimensions will be plotted")
        ax_out = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b), projection='3d')
        ax_out.set_zlabel('z')
    else:
        ax_out = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b))
    ax_out.set_xlabel('x')
    ax_out.set_ylabel('y')
    if axis_equal:
        ax_out.set_aspect('equal')
    ax_out.set_rasterized(True)  # 将此图层栅格化
    ax_out.set_title('OUTPUT')

    if pic_data_out.shape[1] >= 3:
        ax_out.scatter(pic_data_out[:, dim_index[2][0]], pic_data_out[:, dim_index[2][1]], pic_data_out[:, dim_index[2][2]],
                       s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_out, 3)
    else:
        ax_out.scatter(pic_data_out[:, dim_index[2][0]], pic_data_out[:, dim_index[2][1]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_out, 2)

    for p in save_path:
        plt.savefig('%s' % p, bbox_inches='tight', pad_inches=0.3, dpi=600)

    plt.show()


def Plot_ResNet_singlelayer(raw_net, data_in, figcolor=None, fig_row_col=[2, 4], save_path=[], layer_show=[i for i in range(3)],
                *, axis_visible = False, cmap='viridis',
                dim_index=[[0, 1, 2], [0, 1, 2], [0, 1, 2]]):
    if data_in.size()[1] == 1:
        warnings.warn('input data is 1-dimensional')
        pic_data_in = torch.cat((data_in, torch.zeros(data_in.size()[0], 1)), dim=1).detach().numpy()
    else:
        pic_data_in = data_in.detach().numpy()

    plt.figure(figsize=(16, 10))

    if data_in.size()[1] >= 3:
        if data_in.size()[1] >= 4:
            warnings.warn("the dimension of input data is over 3, only the first 3 dimensions will be plotted")
        ax_in = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (0, 0), projection='3d')
        ax_in.set_zlabel('z')
    else:
        ax_in = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (0, 0))
    ax_in.set_xlabel('x')
    ax_in.set_ylabel('y')
    ax_in.set_aspect('equal')
    ax_in.set_rasterized(True)  # 将此图层栅格化
    ax_in.set_title('INPUT')
    if data_in.size()[1] >= 3:
        ax_in.scatter(pic_data_in[:, dim_index[0][0]], pic_data_in[:, dim_index[0][1]], pic_data_in[:, dim_index[0][2]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_in, 3)
    else:
        ax_in.scatter(pic_data_in[:, dim_index[0][0]], pic_data_in[:, dim_index[0][1]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_in, 2)

    assert 1 + len(layer_show) <= fig_row_col[0] * fig_row_col[1]

    show_index = 1

    print("\033[92m请忽略下面中间步骤的创建网络过程\033[0m")
    new_net = torch.nn.Sequential()
    print(new_net)

    for l in layer_show:
        a, b = show_index // fig_row_col[1], show_index % fig_row_col[1]
        show_index += 1
        new_net.append(raw_net.net1[l])
        print(new_net)
        pic_data_hid = new_net(data_in).detach().numpy()

        if pic_data_hid.shape[1] >= 3:
            if pic_data_hid.shape[1] >= 4:
                warnings.warn("the dimension of hidden layer data is over 3, only the selected 3 dimensions will be plotted")
            ax_hid = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b), projection='3d')
            ax_hid.set_zlabel('z')
        else:
            ax_hid = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b))
        ax_hid.set_xlabel('x')
        ax_hid.set_ylabel('y')
        ax_hid.set_aspect('equal')
        ax_hid.set_rasterized(True)  # 将此图层栅格化

        if pic_data_hid.shape[1] >= 3:
            ax_hid.scatter(pic_data_hid[:, dim_index[1][0]], pic_data_hid[:, dim_index[1][1]], pic_data_hid[:, dim_index[1][2]],
                           s=0.5, c=figcolor, cmap=cmap)
            if axis_visible:
                axis_visualize(ax_hid, 3)
        else:
            ax_hid.scatter(pic_data_hid[:, dim_index[1][0]], pic_data_hid[:, dim_index[1][1]], s=0.5, c=figcolor, cmap=cmap)
            if axis_visible:
                axis_visualize(ax_hid, 2)


    for p in save_path:
        plt.savefig('%s' % p, bbox_inches='tight', pad_inches=0.3, dpi=600)

    plt.show()


def Plot_ResNet_noskiplayers(raw_net, data_in, figcolor=None, save_path=[], layer_show=[i for i in range(3)],
                *, axis_visible = False, cmap='viridis', axis_equal=False,
                dim_index=[[0, 1, 2], [0, 1, 2], [0, 1, 2]]):
    fig_row_col = [len(layer_show), 3]
    pic_data = []
    for l in layer_show:
        net1 = torch.nn.Sequential()
        net2 = torch.nn.Sequential()

        net1.append(raw_net.net1)
        net1.append(raw_net.blocks[0:l])
        net2.append(raw_net.net1)
        net2.append(raw_net.blocks[0:l+1])

        pic_data.append(net1(data_in).detach())
        pic_minus = net2(data_in) - net1(data_in)
        pic_data.append(pic_minus.detach())
        pic_data.append(net2(data_in).detach())

    Plot_figdata(figdata=pic_data, figcolor=figcolor, fig_row_col=fig_row_col, save_path=save_path, axis_visible=axis_visible, cmap=cmap,
                 dim_index=dim_index, axis_equal=axis_equal)


def Plot_Smale_MLP_layers(raw_net, data_in, figcolor=None, fig_row_col=[2, 4], save_path=[], layer_show=[i for i in range(3)], tangent_space=False,
                *, axis_visible = False, cmap='viridis', figsize = (16, 10),
                dim_index=[[0, 1, 2], [0, 1, 2], [0, 1, 2]], axis_equal=True):
    # 如果是1维线性数据，则扩容成2维
    if data_in.size()[1] == 1:
        warnings.warn('input data is 1-dimensional')
        pic_data_in = torch.cat((data_in, torch.zeros(data_in.size()[0], 1)), dim=1).detach().numpy()
    else:
        pic_data_in = data_in.detach().numpy()

    plt.figure(figsize=figsize)

    if data_in.size()[1] >= 3:
        if data_in.size()[1] >= 4:
            warnings.warn("the dimension of input data is over 3, only the first 3 dimensions will be plotted")
        ax_in = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (0, 0), projection='3d')
        ax_in.set_zlabel('z')
    else:
        ax_in = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (0, 0))
    ax_in.set_xlabel('x')
    ax_in.set_ylabel('y')
    if axis_equal:
        ax_in.set_aspect('equal')
    ax_in.set_rasterized(True)  # 将此图层栅格化
    ax_in.set_title('INPUT')
    if data_in.size()[1] >= 3:
        ax_in.scatter(pic_data_in[:, dim_index[0][0]], pic_data_in[:, dim_index[0][1]], pic_data_in[:, dim_index[0][2]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_in, 3)
    else:
        ax_in.scatter(pic_data_in[:, dim_index[0][0]], pic_data_in[:, dim_index[0][1]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_in, 2)

    assert 2 + len(layer_show) <= fig_row_col[0] * fig_row_col[1]

    show_index = 1
    print("\033[92m请忽略下面中间步骤的创建网络过程\033[0m")
    for l in layer_show:
        a, b = show_index // fig_row_col[1], show_index % fig_row_col[1]
        show_index += 1
        new_net = raw_net.net1[0: l+1]
        print(new_net)

        pic_data_hid = new_net(data_in).detach().numpy()

        if pic_data_in.shape[1] >= 3:
            if pic_data_in.shape[1] >= 4:
                warnings.warn("the dimension of hidden layer data is over 3, only the selected 3 dimensions will be plotted")
            ax_hid = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b), projection='3d')
            ax_hid.set_zlabel('z')
        else:
            ax_hid = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b))
        ax_hid.set_xlabel('x')
        ax_hid.set_ylabel('y')
        if axis_equal:
            ax_hid.set_aspect('equal')
        ax_hid.set_rasterized(True)  # 将此图层栅格化

        if pic_data_in.shape[1] >= 3:
            ax_hid.scatter(pic_data_hid[:, dim_index[1][0]], pic_data_hid[:, dim_index[1][1]], pic_data_hid[:, dim_index[1][2]],
                           s=0.5, c=figcolor, cmap=cmap)
            if axis_visible:
                axis_visualize(ax_hid, 3)
        else:
            ax_hid.scatter(pic_data_hid[:, dim_index[1][0]], pic_data_hid[:, dim_index[1][1]], s=0.5, c=figcolor, cmap=cmap)
            if axis_visible:
                axis_visualize(ax_hid, 2)

    pic_data_out = raw_net(data_in)
    if pic_data_out.shape[1] == 1:
        warnings.warn('output data is 1-dimensional')
        pic_data_out = torch.cat((pic_data_out, torch.zeros(pic_data_out.shape[0], 1)), dim=1).detach().numpy()
    else:
        pic_data_out = pic_data_out.detach().numpy()

    a, b = show_index // fig_row_col[1], show_index % fig_row_col[1]
    if pic_data_out.shape[1] >= 3:
        if pic_data_out.shape[1] >= 4:
            warnings.warn(
                "the dimension of output data is over 3, only the selected 3 dimensions will be plotted")
        ax_out = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b), projection='3d')
        ax_out.set_zlabel('z')
    else:
        ax_out = plt.subplot2grid((fig_row_col[0], fig_row_col[1]), (a, b))
    ax_out.set_xlabel('x')
    ax_out.set_ylabel('y')
    if axis_equal:
        ax_out.set_aspect('equal')
    ax_out.set_rasterized(True)  # 将此图层栅格化
    ax_out.set_title('OUTPUT')

    if pic_data_out.shape[1] >= 3:
        ax_out.scatter(pic_data_out[:, dim_index[2][0]], pic_data_out[:, dim_index[2][1]], pic_data_out[:, dim_index[2][2]],
                       s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_out, 3)
    else:
        ax_out.scatter(pic_data_out[:, dim_index[2][0]], pic_data_out[:, dim_index[2][1]], s=0.5, c=figcolor, cmap=cmap)
        if axis_visible:
            axis_visualize(ax_out, 2)

    for p in save_path:
        plt.savefig('%s' % p, bbox_inches='tight', pad_inches=0.3, dpi=600)

    plt.show()

if __name__ == '__main__':
    print('最新更改日期：%s' % version_info().get_timeversion())
    print('作者：周琦')
    print('联系方式：2517036487@qq.com')
else:
    print('已导入模型', __name__)


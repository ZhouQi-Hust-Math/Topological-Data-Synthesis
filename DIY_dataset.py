import warnings
import numpy as np
import torch
import math
from TopoML import version_register


torch.set_default_dtype(torch.float64)  # 精度默认为double类型

class version_info(version_register):
    def __init__(self):
        super().__init__(timeversion='260723-22:30')


def make_disk_data(twist=2, sizepara=41):
    x1 = np.array([[0]])
    y1 = np.array([[0]])
    x2 = np.array([[0]])
    y2 = np.array([[0]])
    colors = np.array([[0]])
    for x0 in list(np.linspace(-1, 1, sizepara)):
        for y0 in list(np.linspace(-1, 1, sizepara)):
            r = np.sqrt(x0 ** 2 + y0 ** 2)
            theta = np.angle(complex(x0, y0))
            if 0 < r <= 1:
                x1 = np.concatenate((x1, np.array([[r * np.cos(theta)]])), axis=0)
                y1 = np.concatenate((y1, np.array([[r * np.sin(theta)]])), axis=0)
                x2 = np.concatenate((x2, np.array([[r * np.cos(twist * theta)]])), axis=0)
                y2 = np.concatenate((y2, np.array([[r * np.sin(twist * theta)]])), axis=0)
                colors = np.concatenate((colors, np.array([[r]])), axis=0)

    put = torch.tensor(np.concatenate((x1, y1), axis=1), dtype=torch.float64)
    output = torch.tensor(np.concatenate((x2, y2), axis=1), dtype=torch.float64)
    print('数据集已生成，扭转次数为%d' % twist)
    return put, output, colors


def make_hwangdisk_data(twist=2, sizepara=41):
    x1 = np.array([[0]])
    y1 = np.array([[0]])
    x2 = np.array([[0]])
    y2 = np.array([[0]])
    colors = np.array([[0]])

    def f_linear(x):
        if 0 <= x[1] <= x[0]:
            return np.array([[1, -1],[0, 2]]) @ x

        elif 0 <= x[0] <= x[1]:
            return np.array([[1, -1], [2, 0]]) @ x

        elif x[0] <= 0 and 0 <= x[1]:
            return -f_linear(np.array([x[1], -x[0]]))

        elif x[1] <= 0:
            return f_linear(np.array([-x[0], -x[1]]))

        return None

    for x0 in list(np.linspace(-2, 2, sizepara)):
        for y0 in list(np.linspace(-2, 2, sizepara)):
            r = np.sqrt(np.abs(x0) + np.abs(y0))
            np_vector_in = np.array([[x0], [y0]])
            np_vector_out = f_linear(np_vector_in)

            x1 = np.concatenate((x1, np.array([[x0]])), axis=0)
            y1 = np.concatenate((y1, np.array([[y0]])), axis=0)
            x2 = np.concatenate((x2, np.array([np_vector_out[0]])), axis=0)
            y2 = np.concatenate((y2, np.array([np_vector_out[1]])), axis=0)
            colors = np.concatenate((colors, np.array([[r]])), axis=0)


    put = torch.tensor(np.concatenate((x1, y1), axis=1), dtype=torch.float64)[1:, :]
    output = torch.tensor(np.concatenate((x2, y2), axis=1), dtype=torch.float64)[1:, ]
    colors = colors[1:]
    print('数据集已生成，扭转次数为%d' % twist)
    return put, output, colors


def make_link_data(r=2, sizepara=1000, mindist=2, in_dim=3, out_dim=2):
    # sizepara is the num of segments
    data1 = np.zeros([sizepara, 3])
    data2 = np.zeros([sizepara, 3])
    data3 = np.zeros([sizepara, 2])
    data4 = np.zeros([sizepara, 2])
    data5 = np.zeros([sizepara, 1])
    data6 = np.zeros([sizepara, 1])
    colors = np.zeros([2 * sizepara, 1])
    thetalist = np.linspace(start=0, stop=2*np.pi, num=sizepara, endpoint=False)
    for i in range(sizepara):
        data1[i, :] = [-r / 2 + r * np.cos(thetalist[i]), r * np.sin(thetalist[i]), 0]
        data2[i, :] = [r / 2 + r * np.cos(thetalist[i]), 0, r * np.sin(thetalist[i])]
        data3[i, :] = [-(mindist/2 + r) + r * np.cos(thetalist[i]), r * np.sin(thetalist[i])]
        data4[i, :] = [(mindist/2 + r) + r * np.cos(thetalist[i]), r * np.sin(thetalist[i])]
        data5[i] = 1 + (2 - 1) * i / (sizepara - 1)
        data6[i] = -1 - (2 - 1) * i / (sizepara - 1)
        colors[i] = thetalist[i]
        colors[i+sizepara] = thetalist[i] + 2 * np.pi
    if in_dim == 3 and out_dim == 2:
        put = torch.tensor(np.concatenate((data1, data2), axis=0), dtype=torch.float64)
        output = torch.tensor(np.concatenate((data3, data4), axis=0), dtype=torch.float64)
    elif in_dim == 2 and out_dim == 3:
        put = torch.tensor(np.concatenate((data3, data4), axis=0), dtype=torch.float64)
        output = torch.tensor(np.concatenate((data1, data2), axis=0), dtype=torch.float64)
    elif in_dim == 1 and out_dim == 3:
        put = torch.tensor(np.concatenate((data5, data6), axis=0), dtype=torch.float64)
        output = torch.tensor(np.concatenate((data1, data2), axis=0), dtype=torch.float64)
    elif in_dim == 3 and out_dim == 1:
        put = torch.tensor(np.concatenate((data1, data2), axis=0), dtype=torch.float64)
        output = torch.tensor(np.concatenate((data5, data6), axis=0), dtype=torch.float64)
    else:
        put = torch.tensor(np.concatenate((data1, data2), axis=0), dtype=torch.float64)
        output = torch.tensor(np.concatenate((data3, data4), axis=0), dtype=torch.float64)
        print('输入维数错误，已按照in_dim=3, out_dim=2处理')
    print('数据集已生成，环的半径为%f, 输入维数为%d, 输出维数为%d' % (r, in_dim, out_dim))
    return put, output, colors


def make_belt_data(r1=3, r2=7, sizepara=101, inner=False, sizepara2=51):
    x1 = np.array([[0]])
    y1 = np.array([[0]])
    x2 = np.array([[0]])
    y2 = np.array([[0]])
    colors = np.array([[0]])
    for x0 in list(np.linspace(-r2, r2, sizepara)):
        for y0 in list(np.linspace(-r2, r2, sizepara)):
            r = np.sqrt(x0 ** 2 + y0 ** 2)
            if r1 <= r <= r2:
                theta = np.angle(complex(x0, y0))
                x1 = np.concatenate((x1, np.array([[r * np.cos(theta)]])), axis=0)
                y1 = np.concatenate((y1, np.array([[r * np.sin(theta)]])), axis=0)
                x2 = np.concatenate((x2, np.array([[(r1 + r2 - r) * np.cos(theta)]])), axis=0)
                y2 = np.concatenate((y2, np.array([[(r1 + r2 - r) * np.sin(theta)]])), axis=0)
                colors = np.concatenate((colors, np.array([[r]])), axis=0)
    if inner:
        for x0 in list(np.linspace(-r1, r1, sizepara2)):
            for y0 in list(np.linspace(-r1, r1, sizepara2)):
                r = np.sqrt(x0 ** 2 + y0 ** 2)
                if 0 < r <= r1:
                    theta = np.angle(complex(x0, y0))
                    x1 = np.concatenate((x1, np.array([[r * np.cos(theta)]])), axis=0)
                    y1 = np.concatenate((y1, np.array([[r * np.sin(theta)]])), axis=0)
                    x2 = np.concatenate((x2, np.array([[(r1 + r2 - r) * np.cos(theta)]])), axis=0)
                    y2 = np.concatenate((y2, np.array([[(r1 + r2 - r) * np.sin(theta)]])), axis=0)
                    colors = np.concatenate((colors, np.array([[r1-0.1]])), axis=0)
    x1 = x1[1:, :]
    y1 = y1[1:, :]
    x2 = x2[1:, :]
    y2 = y2[1:, :]
    colors = colors[1:, :]

    put = torch.tensor(np.concatenate((x1, y1), axis=1), dtype=torch.float64)
    output = torch.tensor(np.concatenate((x2, y2), axis=1), dtype=torch.float64)
    print('数据集已生成，环的内半径为%f，外半径为%f' % (r1, r2))
    return put, output, colors


def make_knot_data(p=2, q=3, sizepara=1001, bias=0):
    data1 = np.zeros([sizepara, 1])
    data2 = np.zeros([sizepara, 3])
    colors = np.zeros([sizepara, 1])
    thetalist = np.linspace(start=bias, stop=2*np.pi*p/math.gcd(p, q)-bias, num=sizepara, endpoint=True)
    for i in range(sizepara):
        data1[i] = i * (1 - 0)/(sizepara - 1)
        data2[i, :] = [(2 + np.cos(q * thetalist[i] / p)) * np.cos(thetalist[i]),
                       (2 + np.cos(q * thetalist[i] / p)) * np.sin(thetalist[i]),
                       np.sin(q * thetalist[i] / p)]
        colors[i] = thetalist[i]

    line = torch.tensor(data1, dtype=torch.float64)
    knot = torch.tensor(data2, dtype=torch.float64)
    print('数据集已生成，为(%d, %d)环面扭结' % (p, q))
    return line, knot, colors


def make_klein_data(zmax=1, sizepara=1001):
    thetalist = np.linspace(start=0, stop=2 * np.pi, num=sizepara, endpoint=True)
    data1 = np.zeros([sizepara * 101, 3])
    data2 = np.zeros([sizepara * 101, 3])
    colors = np.zeros([sizepara * 101, 1])

    for i in range(101):
        for j in range(sizepara):
            data1[i * sizepara + j] = [np.cos(thetalist[j]), np.sin(thetalist[j]), zmax/100 * i]
            data2[i * sizepara + j] = [np.cos(thetalist[j])-np.sin(2*np.pi*(zmax/100*i)), np.sin(thetalist[j]),
                                       np.sin(np.pi*(zmax/100*i))]
            colors[i * sizepara + j] = zmax/100 * i
    put = torch.tensor(data1, dtype=torch.float64)
    output = torch.tensor(data2, dtype=torch.float64)
    print('数据集已生成，克莱因瓶zmax=%f' % zmax)
    return put, output, colors


def make_S1_data(r=1, sizepara=10000):
    x1 = np.zeros((sizepara, 1))
    y1 = np.zeros((sizepara, 1))
    x2 = np.zeros((sizepara, 1))
    y2 = np.zeros((sizepara, 1))
    colors = np.zeros([sizepara, 1])
    thetalist = np.linspace(start=0, stop=2 * np.pi, num=sizepara, endpoint=True)
    for i in range(sizepara):
        theta = thetalist[i]
        x1[i] = np.array([[r * np.cos(theta)]])
        y1[i] = np.array([[r * np.sin(theta)]])
        x2[i] = np.array([[r * np.cos(2 * theta)]])
        y2[i] = np.array([[r * np.sin(2 * theta)]])
        colors[i] = np.array([[theta]])
    put = torch.tensor(np.concatenate((x1, y1), axis=1), dtype=torch.float64)
    output = torch.tensor(np.concatenate((x2, y2), axis=1), dtype=torch.float64)
    print('数据集已生成，S1的r=%f' % r)
    return put, output, colors

def make_outrot_data(r1=1, r2=2, sizepara=101, rottheta=np.pi/3):
    # sizepara is the num of segments

    x1 = np.array([[0]])
    y1 = np.array([[0]])
    x2 = np.array([[0]])
    y2 = np.array([[0]])
    colors = np.array([[4]])
    for x0 in list(np.linspace(-r2, r2, sizepara)):
        for y0 in list(np.linspace(-r2, r2, sizepara)):
            r = np.sqrt(x0 ** 2 + y0 ** 2)
            theta = np.angle(complex(x0, y0))
            if 0 < r <= r1:
                x1 = np.concatenate((x1, np.array([[r * np.cos(theta)]])), axis=0)
                y1 = np.concatenate((y1, np.array([[r * np.sin(theta)]])), axis=0)
                x2 = np.concatenate((x2, np.array([[r * np.cos(theta)]])), axis=0)
                y2 = np.concatenate((y2, np.array([[r * np.sin(theta)]])), axis=0)
                colors = np.concatenate((colors, np.array([[4]])), axis=0)
            if r1 < r <= r2:
                x1 = np.concatenate((x1, np.array([[r * np.cos(theta)]])), axis=0)
                y1 = np.concatenate((y1, np.array([[r * np.sin(theta)]])), axis=0)
                x2 = np.concatenate((x2, np.array([[r * np.cos(theta+(r-r1)/(r2-r1)*rottheta)]])), axis=0)
                y2 = np.concatenate((y2, np.array([[r * np.sin(theta+(r-r1)/(r2-r1)*rottheta)]])), axis=0)
                colors = np.concatenate((colors, np.array([[theta]])), axis=0)

    put = torch.tensor(np.concatenate((x1, y1), axis=1), dtype=torch.float64)
    output = torch.tensor(np.concatenate((x2, y2), axis=1), dtype=torch.float64)
    print('数据集已生成，内半径和外半径为%f, %f' % (r1, r2))
    return put, output, colors

def make_swissroll_data(radiusrange=2, thetapara=np.pi, height=1, sizepara=None, in_out = 23):
    if sizepara is None:
        sizepara = [21, 6]
    x1 = np.zeros((sizepara[0] * sizepara[1], 1))
    x2 = np.zeros((sizepara[0] * sizepara[1], 1))
    x3 = np.zeros((sizepara[0] * sizepara[1], 1))
    x4 = np.zeros((sizepara[0] * sizepara[1], 1))
    heightlist = np.linspace(start=0, stop=height, num=sizepara[1], endpoint=True).reshape(sizepara[1], 1)
    radiuslist = np.linspace(start=0, stop=radiusrange, num=sizepara[0], endpoint=True).reshape(sizepara[0], 1)
    for h in range(sizepara[1]):
        for i in range(sizepara[0]):
            x1[h * sizepara[0] + i] = heightlist[h]
            x2[h * sizepara[0] + i] = radiuslist[i] * np.cos(radiuslist[i] * thetapara)
            x3[h * sizepara[0] + i] = radiuslist[i] * np.sin(radiuslist[i] * thetapara)
            x4[h * sizepara[0] + i] = radiuslist[i]
    temp1 = np.concatenate((x1, x2), axis=1)
    if in_out == 23:
        put = torch.tensor(np.concatenate((x4, x1), axis=1), dtype=torch.float64)
        output = torch.tensor(np.concatenate((temp1, x3), axis=1), dtype=torch.float64)
    elif in_out == 32:
        put = torch.tensor(np.concatenate((temp1, x3), axis=1), dtype=torch.float64)
        output = torch.tensor(np.concatenate((x4, x1), axis=1), dtype=torch.float64)
    else:
        warnings.warn('输入输出维数错误')
    colors = x4
    print('数据集已生成，大小为%d乘%d' % (sizepara[0], sizepara[1]))
    return put, output, colors

def make_spiral_data(radiusrange=[0.5, 2.5], rpow=1.0, thetapara=np.pi, sizepara=21, in_out = 12):
    x1 = np.zeros((sizepara, 1))
    x2 = np.zeros((sizepara, 1))
    x3 = np.zeros((sizepara, 1))

    if rpow <= 1.0:
        # r=0处不可微，尽量避免
        assert radiusrange[1] > radiusrange[0] > 0
    elif rpow > 1.0:
        assert radiusrange[1] > radiusrange[0] >= 0

    radiuslist = np.linspace(start=radiusrange[0], stop=radiusrange[1], num=sizepara, endpoint=True).reshape(sizepara, 1)
    for i in range(sizepara):
        x1[i] = radiuslist[i]
        x2[i] = np.power(radiuslist[i], rpow) * np.cos(radiuslist[i] * thetapara)
        x3[i] = np.power(radiuslist[i], rpow) * np.sin(radiuslist[i] * thetapara)

    temp1 = np.concatenate((x2, x3), axis=1)
    if in_out == 12:
        put = torch.tensor(x1, dtype=torch.float64)
        output = torch.tensor(temp1, dtype=torch.float64)
    elif in_out == 21:
        put = torch.tensor(temp1, dtype=torch.float64)
        output = torch.tensor(x1, dtype=torch.float64)
    else:
        warnings.warn('输入输出维数错误')

    colors = radiuslist
    print('数据集已生成, 半径范围为%f->%f, r的阶数为%.1f, 角度变化率为%.1f, 数据集大小为%d' % (radiusrange[0], radiusrange[1], rpow, thetapara, sizepara))
    return put, output, colors


def make_thickSn_data(r1=3.0, r2=7.0, sndim=2, sizepara=21, inner=False):
    # sndim是流形维数，不是环境维数
    assert r1<=r2
    axisdata = np.linspace(start=-r2, stop=r2, endpoint=True, num=sizepara)
    data_raw = axisdata.reshape((sizepara, 1))
    for i in range(1, sndim+1):
        data_temp1 = axisdata[0] * np.ones((np.power(sizepara, i), 1))
        data_temp_new = np.concatenate((data_temp1, data_raw), axis=1)
        for j in axisdata[1:]:
            data_temp1 = j * np.ones((np.power(sizepara, i), 1))
            data_temp2 = np.concatenate((data_temp1, data_raw), axis=1)
            data_temp_new = np.concatenate((data_temp_new, data_temp2), axis=0)
        data_raw = data_temp_new.copy()
    data_sphere = np.ones((1, sndim+1))
    for k in range(np.size(data_raw, 0)):
        if k % 100 == 0:
            print('data_sphere创建进度：%d/%d' % (k+1, np.power(sizepara, sndim+1)))
        if inner:
            if 0 <= np.linalg.norm(data_raw[k, :], ord=2) <= r2:
                data_sphere = np.vstack((data_sphere, data_raw[k, :]))
        else:
            if r1 < np.linalg.norm(data_raw[k, :], ord=2) <= r2:
                data_sphere = np.vstack((data_sphere, data_raw[k, :]))
    data_sphere = np.delete(data_sphere, 0, axis=0)
    data_sphere_reverse = np.copy(data_sphere)

    colors = []
    for m in range(np.size(data_sphere_reverse, 0)):
        r = np.linalg.norm(data_sphere[m, :], ord=2)
        colors.append(r)
        if r < 1e-15:
            # Avoid division by zero at the origin if inner=True
            data_sphere_reverse[m, :] = data_sphere_reverse[m, :] * (r1 + r2 - r) / 1e-15
        else:
            data_sphere_reverse[m, :] = data_sphere_reverse[m, :] * (r1+r2-r) / r
    colors = np.array(colors)

    sphere1 = torch.tensor(data_sphere, dtype=torch.float64)
    sphere2 = torch.tensor(data_sphere_reverse, dtype=torch.float64)

    return sphere1, sphere2, colors


def generate_thinSn_data(n_samples=1000, ambient_dim=3, radius=1.0, noise=0.0):
    data = np.random.randn(n_samples, ambient_dim)
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    data = data / norms
    # Scale by radius
    data *= radius

    # Add noise if specified
    if noise > 0:
        data += np.random.normal(0, noise, data.shape)

    sphere = torch.tensor(data, dtype=torch.float64)
    return sphere


def make_SmaleSphere_data(n_samples=10000, sndim=2, radius=5.0, extra_radius=False):
    # sndim是流形维数，不是环境维数
    data = np.random.randn(n_samples, sndim+1)

    # 2. Normalize each point to lie on the unit sphere
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    data = data / norms

    # 3. Scale by radius
    data_sphere = data * radius

    if extra_radius:
        assert radius > extra_radius
        data1 = data * (radius + extra_radius)
        data2 = data * (radius - extra_radius)
        data_sphere = np.vstack((data_sphere, data1))
        data_sphere = np.vstack((data_sphere, data2))

    data_sphere_reverse = np.copy(data_sphere)

    colors = []
    for m in range(np.size(data_sphere_reverse, 0)):
        r = np.linalg.norm(data_sphere[m, :], ord=2)
        colors.append(r)
        if r < 1e-15:
            # Avoid division by zero at the origin if inner=True
            data_sphere_reverse[m, 0:1 + sndim//2 * 2] = -data_sphere_reverse[m, 0:1 + sndim//2 * 2] * (2 * radius - r) / 1e-15
        else:
            data_sphere_reverse[m, 0:1 + sndim//2 * 2] = -data_sphere_reverse[m, 0:1 + sndim//2 * 2] * (2 * radius - r) / r
    colors = np.array(colors)

    sphere1 = torch.tensor(data_sphere, dtype=torch.float64)
    sphere2 = torch.tensor(data_sphere_reverse, dtype=torch.float64)

    return sphere1, sphere2, colors

def make_polyline_data(points=[[0], [0]], per_num_points=100):
    """Generate a piecewise-linear map from [0, 1] to a polyline.

    The interval [i / num_segment, (i + 1) / num_segment] is mapped
    linearly onto the segment from points[i] to points[i + 1].
    """
    points_array = np.asarray(points, dtype=np.float64)
    if points_array.ndim != 2 or len(points_array) < 2:
        raise ValueError('points必须是至少包含两个点的二维list')
    if not isinstance(per_num_points, int) or per_num_points <= 0:
        raise ValueError('per_num_points必须是正整数')

    num_segment = len(points) - 1
    parameter = np.linspace(0.0, 1.0, num_segment * per_num_points + 1, endpoint=True)
    # t=1 belongs to the last segment; all other t values belong to
    # segment floor(t * num_segment).
    segment_index = np.minimum(
        (parameter * num_segment).astype(int),
        num_segment - 1,
    )
    local_parameter = parameter * num_segment - segment_index
    polyline = (
        (1.0 - local_parameter[:, None]) * points_array[segment_index]
        + local_parameter[:, None] * points_array[segment_index + 1]
    )

    put = torch.tensor(parameter[:, None], dtype=torch.float64)
    output = torch.tensor(polyline, dtype=torch.float64)
    colors = parameter[:, None]
    return put, output, colors

if __name__ == '__main__':
    print('最新更改时间版本：%s' % version_info().get_timeversion())
    print('作者：周琦')
    print('联系方式：2517036487@qq.com')
else:
    print('已导入数据集', __name__)

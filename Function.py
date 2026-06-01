import torch
import sympy
from TopoDataSyn import version_register

class version_info(version_register):
    def __init__(self):
        super().__init__(timeversion='260601-15:56')

# 自定义带可学习参数的激活函数 (已修正权重范围限制)
class PELU(torch.nn.Module):
    def __init__(
            self, num_parameters: int = 1, init: float = 1.0, device=None, dtype=None
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        self.num_parameters = num_parameters
        super().__init__()
        # 可学习参数 a
        self.init = init
        self.weight = torch.nn.Parameter(torch.empty(num_parameters, **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """
        Resets parameters based on their initialization used in ``__init__``.
        """
        torch.nn.init.constant_(self.weight, self.init)

    def forward(self, x):
        # 强制 weight 为非负数
        with torch.no_grad():
            self.weight.clamp_(min=0)
            
        if self.num_parameters == 1:
            return torch.where(x >= 0, x, self.weight * (torch.exp(x) - 1))
        else:
            # Broadcast weight over the second dimension (channel dimension)
            # x is expected to have shape (N, C, ...) where C == num_parameters
            shape = [1, self.num_parameters] + [1] * (x.dim() - 2)
            return torch.where(x >= 0, x, self.weight.view(*shape) * (torch.exp(x) - 1))


class PLeakyReLU(torch.nn.Module):
    def __init__(
            self, num_parameters: int = 1, init: float = 1.0, device=None, dtype=None
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        self.num_parameters = num_parameters
        super().__init__()
        # 可学习参数 a
        self.init = init
        self.weight = torch.nn.Parameter(torch.empty(num_parameters, **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """
        Resets parameters based on their initialization used in ``__init__``.
        """
        torch.nn.init.constant_(self.weight, self.init)

    def forward(self, x):
        # 强制 weight 在 (0, 1) 之间
        with torch.no_grad():
            self.weight.clamp_(min=1e-4, max=1-1e-4)

        if self.num_parameters == 1:
            return torch.where(x >= 0, x, self.weight * x)
        else:
            # Broadcast weight over the second dimension (channel dimension)
            # x is expected to have shape (N, C, ...) where C == num_parameters
            shape = [1, self.num_parameters] + [1] * (x.dim() - 2)
            return torch.where(x >= 0, x, self.weight.view(*shape) * x)


def Tensor_Jordan_SVD(matrix_tensor: torch.Tensor):
    """
    对于一个torch.tensor:
    - 如果是方阵，则依次返回Jordan分解、行列式、奇异值分解；
    - 如果不是方阵，则返回False，False，奇异值分解。
    """
    if matrix_tensor.dim() != 2:
        raise ValueError("输入的 tensor 必须是二维矩阵")
    # 奇异值分解 SVD (对所有矩阵都适用)
    # torch.linalg.svd 返回 U, S, Vh (其中 matrix = U @ diag(S) @ Vh)
    # 注意：根据 PyTorch 版本，默认可能返回 (U, S, Vh)
    svd_result = torch.linalg.svd(matrix_tensor)
    # 判断是否为方阵
    is_square = matrix_tensor.shape[0] == matrix_tensor.shape[1]
    if is_square:
        # 1. 计算行列式
        # 注意: torch.linalg.det 要求输入 tensor 的数据类型为浮点型或复数型
        det_result = torch.linalg.det(matrix_tensor.to(torch.float32))
        # 2. 计算 Jordan 分解 (借助 SymPy)
        try:
            # 将 PyTorch Tensor 转换为 numpy 数组，再转换为 SymPy 矩阵
            sympy_matrix = sympy.Matrix(matrix_tensor.detach().cpu().numpy())
            # jordan_form() 返回 (P, J)，使得 original_matrix = P * J * P**-1
            P, J = sympy_matrix.jordan_form()
            jordan_result = (P, J)
        except Exception as e:
            print(f"Jordan 分解计算失败: {e}")
            jordan_result = None
        return jordan_result, det_result, svd_result
    else:
        return False, False, svd_result


class Smale_Weight_MLP_Loss(torch.nn.Module):
    def __init__(self, model, blockdepth=1, det_weight:float=100.0, margin:float=1e-4):
        super(Smale_Weight_MLP_Loss, self).__init__()
        self.model = model
        self.blockdepth = blockdepth
        self.det_weight = det_weight
        self.margin = margin
        self.mse_fn = torch.nn.MSELoss()

    def forward(self, output, target):
        # 1. 计算基本的 MSE 误差
        mse_loss = self.mse_fn(output, target)
        # 2. 计算行列式惩罚项
        det_penalty = 0.0
        W = torch.eye(self.model.net1[0].weight.shape[1]).to(output.device)
        # 遍历 net.net1 中的所有子模块
        for name, layer in self.model.net1.named_children():
            if isinstance(layer, torch.nn.Linear):
                W = layer.weight @ W
        d = torch.linalg.det(W @ W.T)
        # 惩罚项：如果 d < margin，则产生惩罚
        # 使用 ReLU(margin - d) 确保当 d > margin 时导数为 0
        det_penalty += torch.relu(self.margin - d)

        for name, layer in self.model.net2.named_children():
            if isinstance(layer, torch.nn.Linear):
                W = layer.weight
                d = torch.linalg.det(W)
                # 惩罚项：如果 d < margin，则产生惩罚
                # 使用 ReLU(margin - d) 确保当 d > margin 时导数为 0
                det_penalty += torch.relu(self.margin - d)
        
        # 总损失 = MSE + lambda * Penalty
        total_loss = mse_loss + self.det_weight * det_penalty
        return total_loss


class WeightConstraint_ResNet_Loss(torch.nn.Module):
    def __init__(self, model, c:float=0.99, width:int=3, Homo=False, weight:float=100.0, margin:float=1e-4):
        super().__init__()
        if c <= 0:
            raise ValueError("c must be positive.")
        self.model = model
        self.width = width
        self.weight = weight
        self.margin = margin
        self.mse_fn = torch.nn.MSELoss()
        self.c = c
        self.Homo = Homo

    def forward(self, output, target):
        # 1. 计算基本的 MSE 误差
        mse_loss = self.mse_fn(output, target)
        # for name, param in self.model.named_parameters():
        #    if "weight" in name:
        #        print(f"{name}: {param.data}")
        # 2. 计算行列式惩罚项
        det_penalty = 0.0

        # 遍历 net.net1 中的所有子模块
        if not self.Homo:
            for name, layer in self.model.net1.named_modules():
                if isinstance(layer, torch.nn.Linear):
                    W = layer.weight[0:self.width, 0:self.width]
                    d = torch.linalg.det(W)
                    # 惩罚项：如果 d < margin，则产生惩罚
                    # 使用 ReLU(margin - d) 确保当 d > margin 时导数为 0
                    det_penalty += torch.relu(self.margin - d)

            for name, layer in self.model.net2.named_modules():
                if isinstance(layer, torch.nn.Linear):
                    W = layer.weight[0:self.width, 0:self.width]
                    d = torch.linalg.det(W)
                    # 惩罚项：如果 d < margin，则产生惩罚
                    # 使用 ReLU(margin - d) 确保当 d > margin 时导数为 0
                    det_penalty += torch.relu(self.margin - d)

        for module, block in self.model.blocks.named_modules():
            if isinstance(block, torch.nn.Linear):
                d = torch.sqrt(torch.trace(block.weight @ block.weight.T))
                # 惩罚项：如果 d < margin，则产生惩罚
                # 使用 ReLU(d-c) 确保当 d < c 时导数为 0
                det_penalty += torch.relu(d - self.c)

        # 总损失 = MSE + lambda * Penalty
        total_loss = mse_loss + self.weight * det_penalty
        return total_loss


class Norm_Frob_projection(torch.nn.Module):
    """
            Project a matrix onto the spectral norm ball:
                { W : ||W||_2 <= c }
            Usage:
                projector = Project_ResNet_spectral_norm(c=0.99)
                projector(W)
    """
    def __init__(self, c: float = 0.99):
        super().__init__()

        if c <= 0:
            raise ValueError("c must be positive.")
        self.c = c

    @torch.no_grad()
    def forward(self, W: torch.Tensor) -> torch.Tensor:
        """
        In-place projection of W onto {A : ||A||_2 <= c}.

        Args:
            W: 2D tensor, usually a weight matrix.

        Returns:
            The projected W itself.
        """
        if W.ndim != 2:
            raise ValueError("SpectralNormProjector expects a 2D matrix.")

        # ||W||_2
        sigma = torch.norm(W, p='fro')
        # c as tensor on the same device/dtype as W
        c_tensor = torch.tensor(self.c, dtype=W.dtype, device=W.device)
        # scale = c / max(c, ||W||_2)
        scale = c_tensor / torch.maximum(c_tensor, sigma)
        # in-place update
        W.mul_(scale)
        return W


class Project_ResNet_spectral_norm(torch.nn.Module):
    def __init__(self, c: float = 0.99):
        super().__init__()
        if c <= 0:
            raise ValueError("c must be positive.")
        self.c = c
        self.proj_fn = Norm_Frob_projection(c=self.c)

    @torch.no_grad()
    def forward(self, ResNet: torch.nn.Module) -> None:
        """
        Apply spectral norm projection to all nn.Linear layers in model.

        Parameters:
            ResNet: a torch.nn.Module containing Linear layers (defined as ResNet() in TopoDataSyn/NN_model.py).

        Returns:
            The same model, after in-place projection.
        """
        for module in ResNet.blocks:
            for block in module.model:
                if isinstance(block, torch.nn.Linear):
                    block.weight = self.proj_fn(block.weight)


def Affine_Procrustes(X: torch.Tensor, Y: torch.Tensor):
    """
    Solve the affine least-squares problem

        min_{W, B} || W X + B 1^T - Y ||_F^2

    where X, Y are point sets with shape (d, n), i.e.,
    each column is one point.

    Parameters
    ----------
    X : torch.Tensor
        Source point set, shape (d, n).
    Y : torch.Tensor
        Target point set, shape (d, n).

    Returns
    -------
    W : torch.Tensor
        Optimal linear part, shape (d, d).
    B : torch.Tensor
        Optimal translation vector, shape (d, 1).
    frob_norm : torch.Tensor
        Frobenius norm || W X + B 1^T - Y ||_F.
    frob_norm_sq : torch.Tensor
        Squared Frobenius norm || W X + B 1^T - Y ||_F^2.

    Example
    ---------
torch.manual_seed(0)

d = 3
n = 20

X = torch.randn(d, n)

W_true = torch.tensor([
    [2.0, 0.5, 0.0],
    [0.0, 1.5, -0.3],
    [0.2, 0.0, 1.0],
])

B_true = torch.tensor([[1.0], [-2.0], [0.5]])

Y = W_true @ X + B_true

W_hat, B_hat, frob_norm, frob_norm_sq = affine_procrustes(X, Y)
    """

    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must be 2D tensors with shape (d, n).")

    if X.shape != Y.shape:
        raise ValueError(f"X and Y must have the same shape, got {X.shape} and {Y.shape}.")

    d, n = X.shape

    if n == 0:
        raise ValueError("X and Y must contain at least one point.")

    # Compute centroids
    x_bar = X.mean(dim=1, keepdim=True)  # shape (d, 1)
    y_bar = Y.mean(dim=1, keepdim=True)  # shape (d, 1)

    # Center the point sets
    X_c = X - x_bar
    Y_c = Y - y_bar

    # Solve W X_c ≈ Y_c.
    # The Moore-Penrose pseudoinverse handles both full-rank and rank-deficient cases.
    W = Y_c @ torch.linalg.pinv(X_c)

    # Optimal translation
    B = y_bar - W @ x_bar

    # Residual
    residual = W @ X + B - Y

    frob_norm = torch.linalg.norm(residual, ord="fro")
    frob_norm_sq = frob_norm ** 2

    return W, B, frob_norm, frob_norm_sq

import numpy as np
from torch.utils.data import Dataset
import torch
import scipy.io
import string
from sklearn.preprocessing import MinMaxScaler
import os

class DatasetNpz(Dataset):
   import os
import numpy as np
from torch.utils.data import Dataset  # 确保导入了Dataset基类

class DatasetNpz(Dataset):
    def __init__(self, name):
        # 1. 获取当前文件 dataloader.py 的绝对路径
        # 路径示例：D:/Pycharm/Refine_PDMC-RCL-MAIN2/src/data/dataloader.py
        current_file_path = os.path.abspath(__file__)
        
        # 2. 获取当前文件所在的目录 (src/data)
        # 路径示例：D:/Pycharm/Refine_PDMC-RCL-MAIN2/src/data
        data_dir = os.path.dirname(current_file_path)
        
        # 3. 获取项目的根目录 (Refine_PDMC-RCL-MAIN2)
        # 路径示例：D:/Pycharm/Refine_PDMC-RCL-MAIN2
        project_root = os.path.abspath(os.path.join(data_dir, '../../'))
        
        # 4. 拼接出 dataset 文件夹的绝对路径
        # 路径示例：D:/Pycharm/Refine_PDMC-RCL-MAIN2/dataset
        dataset_dir = os.path.join(project_root, 'dataset')
        
        # 5. 拼接最终的 .npz 文件完整路径
        file_path = os.path.join(dataset_dir, f"{name}.npz")

        # 【调试用】运行前可以取消注释，打印一下路径看是否正确
        # print(f"正在尝试读取文件: {file_path}")
        # if not os.path.exists(file_path):
        #     print(f"错误：文件不存在，请检查路径")

        # 6. 读取数据
        data = np.load(file_path)
        
        # 以下是你的原有逻辑
        self.n_views = int(data["n_views"])  # 读取视图数M，从.npz中提取n_views并转为整数，保存为实例属性，供后续模型初始化使用。
        self.labels = data["labels"].reshape(-1, 1)  # 读取标签Y，reshape为(N, 1)形状
                                                     # reshape(-1, 1)将标签从一维数组转为二维列向量，方便后续与模型输出对齐。
                                                    #标 签用于聚类性能评估（ACC、NMI 等），对应真实簇分配
        self.n_clusters = len(np.unique(self.labels))# 计算聚类数K，对应论文中的K，np.unique()提取唯一标签，len()得到聚类数K，用于初始化模型的聚类头。
        self.data_views = []  # 初始化列表，存储所有视图的特征矩阵
        self.view_dims = []  # 初始化列表，存储每个视图的维度d_m

        for v in range(self.n_views):
            data_view = data[f"view_{v}"].astype(np.float32)  # 读取第v个视图，转为float32
            self.data_views.append(data_view)  # 将该视图特征加入列表
            self.view_dims.append(data_view.shape[1])  # 记录该视图的维度（列数）
            # 循环读取每个视图（view_0到view_{M-1}）；astype(np.float32)将数据转为 32 位浮点数，节省内存并适配 PyTorch 训练；
            # data_view.shape[1]得到该视图的特征维度dm。
            # PDMC-RCL 需要为每个视图单独训练编码器（network.py中的Encoder），view_dims用于初始化各视图编码器的输入维度。
        self.data_size = self.data_views[0].shape[0]  # 记录样本总数N（所有视图样本数一致）
        # 取第一个视图的行数作为样本总数N，多视图聚类假设所有视图样本数对齐。

    def __len__(self):
        return self.data_size  # 返回样本总数N，PyTorch DataLoader需要该方法
    # PyTorch的Dataset基类要求实现__len__，返回数据集的总样本数，供DataLoader划分批次。
    def __getitem__(self, idx):
        return [torch.from_numpy(view[idx]) for view in self.data_views], \
               torch.from_numpy(self.labels[idx]), \
               torch.from_numpy(np.array(idx)).long()
        # 第一部分：列表推导式，遍历所有视图，提取第idx个样本的特征，torch.from_numpy()将 numpy 数组转为 PyTorch Tensor，返回一个多视图 Tensor 列表（对应论文中的{Xm}）。
        # 第二部分：提取第idx个样本的标签并转为 Tensor。
        # 第三部分：将样本索引idx转为 long 类型 Tensor，用于对比学习中定位样本（如难负样本采样、跨视图正样本配对）。

class DatasetMat(Dataset):
    def __init__(self, name, n_views):
        data = scipy.io.loadmat('../../dataset/' + f'{name}.mat')
        self.labels = data['Y'].astype(np.float32).reshape(-1, 1)  # 读取标签Y，转float32并reshape
        self.n_views = n_views  # 视图数需手动传入（该.mat格式未存储n_views）
        self.n_clusters = len(np.unique(self.labels))  # 计算聚类数K
        self.data_views = []
        self.view_dims = []

        for v in range(self.n_views):
            data_view = data['X'][v][0].astype(np.float32)# 读取第v个视图：X是嵌套结构
            self.data_views.append(data_view)
            self.view_dims.append(data_view.shape[1])
        # 该.mat格式中，X是嵌套数组，data['X'][v][0]提取第v个视图的特征矩阵。
        self.data_size = self.data_views[0].shape[0]

    def __len__(self):
        return self.data_size

    def __getitem__(self, idx):
        return [torch.from_numpy(view[idx]) for view in self.data_views], \
               torch.from_numpy(self.labels[idx]), \
               torch.from_numpy(np.array(idx)).long()
# __len__与__getitem__
# 与DatasetNpz完全一致，返回多视图特征、标签和索引。

class DatasetMat2(Dataset):
    #适配存储结构为X1/X2/...（单视图命名）、Y（标签需转置）的.mat数据集，且视图特征需去掉最后一列。
    def __init__(self, name, view):
        data = scipy.io.loadmat('../../dataset/' + f'{name}.mat')  # 硬编码路径
        self.n_views = view
        self.data_views = []
        self.labels = data['Y'].T  # 标签需转置：该数据集Y是(1, N)形状，转置为(N, 1)
        self.view_dims = []
        self.n_clusters = len(np.unique(self.labels))
        for i in range(view):
            self.data_views.append(data['X' + str(i + 1)][:, :-1].astype(np.float32))  # 视图名为X1/X2...，且去掉最后一列
            self.view_dims.append(data['X' + str(i + 1)][:, :-1].shape[1])
            # data['X' + str(i + 1)]读取X1/X2等视图；[:, :-1]去掉最后一列（可能该数据集最后一列是冗余信息或旧标签）。
        self.data_size = self.data_views[0].shape[0]

    def __len__(self):
        return self.data_size

    def __getitem__(self, idx):
        data_getitem = []
        for i in range(self.n_views):
            data_getitem.append(torch.from_numpy(self.data_views[i][idx]))
        return data_getitem, torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()


class DatasetMat3(Dataset):
    # 专门适配Caltech-3V/4V/5V数据集，存储结构为view_0/view_1/...、labels，路径为硬编码绝对路径（调试用）。
    def __init__(self, name, view):
        # 替换原来的 data = scipy.io.loadmat('../dataset/' + f'{name}.mat')
        # 注意：路径中的反斜杠要改成正斜杠，或用双反斜杠
        data_path = "D:/Pycharm/Refine_PDMC-RCL-main2/dataset/" + f"{name}.mat"
        # 或者用双反斜杠：data_path = "D:\\Pycharm\\Refine_PDMC-RCL-main2\\dataset\\" + f"{name}.mat"
        print("加载数据集路径：", data_path)  # 打印路径，方便核对
        data = scipy.io.loadmat(data_path)
        self.n_views = view
        self.data_views = []
        self.labels = data['labels'].T  # 标签从'labels'键读取并转置
        self.view_dims = []
        self.n_clusters = len(np.unique(self.labels))
        for i in range(view):
            self.data_views.append(data[f"view_{i}"][:, :-1].astype(np.float32))  # 视图名为view_0/view_1...，去掉最后一列
            self.view_dims.append(data[f"view_{i}"][:, :-1].shape[1])
        # 该格式完全匹配Caltech系列多视图数据集的存储结构，view_{i}对应论文中的第i个视图Xi。
        self.data_size = self.data_views[0].shape[0]

    def __len__(self):
        return self.data_size

    def __getitem__(self, idx):
        data_getitem = []
        for i in range(self.n_views):
            data_getitem.append(torch.from_numpy(self.data_views[i][idx]))
        return data_getitem, torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()


class NUSWIDE(Dataset):
    def __init__(self, view):
        data = scipy.io.loadmat('../../dataset/NUSWIDE.mat')  # 硬编码路径，固定文件名
        self.n_views = view
        self.data_views = []
        self.labels = data['Y'].T
        self.view_dims = []
        self.n_clusters = len(np.unique(self.labels))
        for i in range(view):
            self.data_views.append(data['X' + str(i + 1)][:, :-1].astype(np.float32))  # X1/X2...，去掉最后一列
            self.view_dims.append(data['X' + str(i + 1)][:, :-1].shape[1])
        self.data_size = self.data_views[0].shape[0]

    def __len__(self):
        return self.data_size

    def __getitem__(self, idx):
        data_getitem = []
        for i in range(self.n_views):
            data_getitem.append(torch.from_numpy(self.data_views[i][idx]))
        return data_getitem, torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()


class BDGP(Dataset):
    def __init__(self, view):
        data = scipy.io.loadmat('../../dataset/BDGP.mat')  # 固定文件名
        self.n_views = view
        self.data_views = []
        self.labels = data['Y'].T
        self.view_dims = []
        self.n_clusters = len(np.unique(self.labels))
        for i in range(view):
            self.data_views.append(data['X' + str(i + 1)].astype(np.float32))  # 不去掉最后一列
            self.view_dims.append(data['X' + str(i + 1)].shape[1])
        self.data_size = self.data_views[0].shape[0]

    def __len__(self):
        return self.data_size

    def __getitem__(self, idx):
        data_getitem = []
        for i in range(self.n_views):
            data_getitem.append(torch.from_numpy(self.data_views[i][idx]))
        return data_getitem, torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()


class fashion(Dataset):
    def __init__(self, view):
        data = scipy.io.loadmat('../../dataset/fashion.mat')
        self.n_views = view
        self.data_views = []
        self.labels = data['Y'].T
        self.view_dims = []
        self.n_clusters = len(np.unique(self.labels))
        for i in range(view):
            self.data_views.append(data['X' + str(i + 1)].astype(np.float32))
            self.view_dims.append(data['X' + str(i + 1)].shape[1])
        self.data_size = self.data_views[0].shape[0]

    def __len__(self):
        return self.data_size

    def __getitem__(self, idx):
        data_getitem = []
        for i in range(self.n_views):
            data_getitem.append(torch.from_numpy(self.data_views[i][idx]))
        return data_getitem, torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()


def load_data(dataset):
    dataset_name = ["Caltech-3V", "Caltech-4V"]  # 冗余：未使用

    if dataset == 'Caltech-3V':
        dataset = DatasetMat3(dataset, view=3)  # Caltech-3V用DatasetMat3，视图数3
    elif dataset == 'Caltech-4V':
        dataset = DatasetMat3(dataset, view=4)  # Caltech-4V用DatasetMat3，视图数4
    elif dataset == 'Caltech-5V':
        dataset = DatasetMat3(dataset, view=5)  # Caltech-5V用DatasetMat3，视图数5
    elif dataset == 'Caltech-6V':
        dataset = DatasetNpz(dataset)  # Caltech-6V用DatasetNpz（.npz格式）

    else:
        raise NotImplementedError # 未实现的数据集抛出错误
    # 以下为旧代码，被注释掉，支持更多数据集
    # dataset_name = ["Caltech-2V", "Caltech-3V", "Caltech-4V", "Caltech-5V", "Caltech-6V", "NUSWIDE-OBJECT"]
    #
    # if dataset in dataset_name:
    #     dataset = DatasetNpz(dataset)
    # elif dataset == 'fashion':
    #     dataset = fashion(view=3)
    # elif dataset == 'prokaryotic':
    #     dataset = DatasetMat(dataset, n_views=3)
    # elif dataset == 'BDGP':
    #     dataset = BDGP(view=2)
    # elif dataset == 'NUSWIDE':
    #     dataset = NUSWIDE(view=2)
    #
    # else:
    #     raise NotImplementedError

    dims = dataset.view_dims  # 提取各视图维度d_m，对应论文的{d_1, d_2, ..., d_M}
    view = dataset.n_views  # 提取视图数M
    class_num = dataset.n_clusters  # 提取聚类数K
    data_size = dataset.data_size  # 提取样本数N

    return dataset, dims, view, class_num, data_size

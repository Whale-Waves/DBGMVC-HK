import numpy as np
import scipy.io as sio


def load_mat(path):
    """Loads data from .mat file containing X and y variables.
       Works with both COIL20 and ORL datasets."""
    try:
        data = sio.loadmat(path)
        print(f"已加载.mat文件。发现变量: {list(data.keys())}")

        # 检查标签变量y
        if 'y' not in data:
            raise ValueError("在.mat文件中未找到变量'y'")
        Y = np.squeeze(data['y'])  # 压缩冗余维度
        
        # 从路径获取数据集名称
        dataset_name = path.split('/')[-1].split('.')[0].upper()
        print(f"处理数据集: {dataset_name}")

        # 从X获取多视图数据
        if 'X' not in data:
            raise ValueError("在.mat文件中未找到变量'X'")
        
        X = data['X']
        X_list = []
        
        # Caltech101-7数据集特殊处理
        if "CALTECH101-7" in dataset_name:
            num_views = X.shape[0]  # 获取视图数量
            print(f"Caltech101-7数据集，包含{num_views}个视图")
            for i in range(num_views):
                view_data = X[i, 0]  # 提取视图数据
                view_data = view_data.astype(np.float32)  # 确保是float32类型
                print(f"  已加载视图{i+1}，形状为{view_data.shape}")
                X_list.append(view_data)
        # Yale数据集特殊处理
        elif dataset_name == "YALE":
            num_views = X.shape[0]  # 获取视图数量
            print(f"Yale数据集，包含{num_views}个视图")
            for i in range(num_views):
                view_data = X[i, 0]  # 提取视图数据
                view_data = view_data.astype(np.float32)  # 确保是float32类型
                print(f"  已加载视图{i+1}，形状为{view_data.shape}")
                X_list.append(view_data)
        else:
            # 处理其他数据集的常规逻辑
            num_views = X.shape[0]  # 获取视图数量
            for i in range(num_views):
                view_data = X[i][0]  # 提取视图数据
                view_data = view_data.astype(np.float32)  # 确保是float32类型
                print(f"  已加载视图{i+1}，形状为{view_data.shape}")
                X_list.append(view_data)

        if not X_list:
            raise ValueError("在X变量中未找到视图")

        print(f"返回{len(X_list)}个视图和标签，标签形状为{Y.shape}")
        
        # 调整标签从1开始（如果需要）
        if np.min(Y) == 0:
            print(f"将{dataset_name}标签从0开始转换为从1开始的索引以兼容模型")
            Y = Y + 1
            
        return X_list, Y

    except FileNotFoundError:
        print(f"错误：未找到文件{path}")
        raise
    except KeyError as e:
        print(f"错误：.mat文件中缺少预期的键{e}，位置{path}")
        raise
    except ValueError as e:
        print(f"处理.mat文件数据时出错：{e}")
        raise
    except Exception as e:
        print(f"加载{path}时发生意外错误：{e}")
        raise










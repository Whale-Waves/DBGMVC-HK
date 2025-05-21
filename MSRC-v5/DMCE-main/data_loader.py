import numpy as np
import scipy.io as sio


def load_mat(path):
    """Loads data from .mat file containing X and y variables.
       Works with both COIL20 and ORL datasets."""
    try:
        data = sio.loadmat(path)
        print(f"Loaded .mat file. Variables found: {list(data.keys())}")

        # Check for label variable y
        if 'y' not in data:
            raise ValueError("Variable 'y' not found in .mat file.")
        Y = np.squeeze(data['y'])  # Squeeze removes redundant dimensions
        
        # Get dataset name from path
        dataset_name = path.split('/')[-1].split('.')[0].upper()
        print(f"Processing dataset: {dataset_name}")

        # Get multi-view data from X
        if 'X' not in data:
            raise ValueError("Variable 'X' not found in .mat file.")
        
        X = data['X']
        X_list = []
        
        # MSRC-v5数据集特殊处理
        if dataset_name == "MSRC-V5" or "MSRC" in dataset_name:
            print(f"MSRC-v5 dataset detected with shape {X.shape}")
            num_views = X.shape[0]  # 获取视图数量
            
            # MSRC-v5数据集的特殊结构处理
            for i in range(num_views):
                view_data = X[i, 0]  # 提取视图数据
                print(f"  Found and loaded view {i+1} with shape {view_data.shape}")
                view_data = view_data.astype(np.float32)  # 确保是float32类型
                X_list.append(view_data)
                
        # Yale数据集特殊处理
        elif dataset_name == "YALE":
            num_views = X.shape[0]  # 获取视图数量
            print(f"Yale dataset detected with {num_views} views")
            for i in range(num_views):
                view_data = X[i, 0]  # 提取视图数据
                view_data = view_data.astype(np.float32)  # 确保是float32类型
                print(f"  Found and loaded view {i+1} with shape {view_data.shape}")
                X_list.append(view_data)
        else:
            # 处理其他数据集的常规逻辑
            num_views = X.shape[0]  # 获取视图数量
            for i in range(num_views):
                view_data = X[i][0]  # 提取视图数据
                view_data = view_data.astype(np.float32)  # 确保是float32类型
                print(f"  Found and loaded view {i+1} with shape {view_data.shape}")
                X_list.append(view_data)

        if not X_list:
            raise ValueError("No views found in X variable.")

        print(f"Returning {len(X_list)} views and labels with shape {Y.shape}")
        
        # 调整标签从1开始（如果需要）
        if np.min(Y) == 0:
            print(f"Converting {dataset_name} labels from 0-based to 1-based indexing for model compatibility")
            Y = Y + 1
            
        return X_list, Y

    except FileNotFoundError:
        print(f"Error: File not found at {path}")
        raise
    except KeyError as e:
        print(f"Error: Missing expected key {e} in the .mat file at {path}")
        raise
    except ValueError as e:
        print(f"Error processing data in .mat file: {e}")
        raise
    except Exception as e:
        print(f"An unexpected error occurred loading {path}: {e}")
        raise


def load_hs_mat(path):
    """直接从预处理好的.mat文件中加载谱嵌入Hs和标签y。"""
    try:
        data = sio.loadmat(path)
        print(f"加载预处理的Hs数据，已找到变量: {list(data.keys())}")

        if 'Y' not in data: # Expects 'Y' from the matlab script
            raise ValueError("变量'Y'在.mat文件中未找到。")
        Y_loaded = np.squeeze(data['Y'])

        if 'Hs' not in data:
            raise ValueError("变量'Hs'在.mat文件中未找到。")
        
        Hs_from_mat = data['Hs'] 
        Hs_list = []
        
        if not isinstance(Hs_from_mat, np.ndarray):
            raise ValueError(f"Hs变量期望为NumPy数组，但得到 {type(Hs_from_mat)}")

        # Scenario 1: Hs is a cell array from MATLAB, loaded as numpy array of dtype=object
        if Hs_from_mat.dtype == object:
            print(f"  检测到Hs为对象数组 (可能源自MATLAB cell数组)，形状为: {Hs_from_mat.shape}")
            # Expecting shape (1, num_views) from the MATLAB script
            if Hs_from_mat.ndim == 2 and Hs_from_mat.shape[0] == 1:
                num_views_in_cell = Hs_from_mat.shape[1]
                print(f"  从 (1, {num_views_in_cell}) 的对象数组中提取视图...")
                for i in range(num_views_in_cell):
                    view_data = Hs_from_mat[0, i]
                    if not isinstance(view_data, np.ndarray):
                        raise ValueError(f"Hs[0,{i}]中的元素不是预期的NumPy数组。得到类型: {type(view_data)}")
                    Hs_list.append(view_data.astype(np.float32))
                    print(f"  已加载视图 {i+1} (来自cell)，形状为 {view_data.shape}")
            # Alternative object array shape (e.g., num_views, 1)
            elif Hs_from_mat.ndim == 2 and Hs_from_mat.shape[1] == 1:
                num_views_in_cell = Hs_from_mat.shape[0]
                print(f"  从 ({num_views_in_cell}, 1) 的对象数组中提取视图...")
                for i in range(num_views_in_cell):
                    view_data = Hs_from_mat[i, 0]
                    if not isinstance(view_data, np.ndarray):
                        raise ValueError(f"Hs[{i},0]中的元素不是预期的NumPy数组。得到类型: {type(view_data)}")
                    Hs_list.append(view_data.astype(np.float32))
                    print(f"  已加载视图 {i+1} (来自cell)，形状为 {view_data.shape}")
            elif Hs_from_mat.ndim == 1 : # A flat list of objects
                num_views_in_cell = Hs_from_mat.shape[0]
                print(f"  从1D对象数组 (长度 {num_views_in_cell}) 中提取视图...")
                for i in range(num_views_in_cell):
                    view_data = Hs_from_mat[i]
                    if not isinstance(view_data, np.ndarray):
                        raise ValueError(f"Hs[{i}]中的元素不是预期的NumPy数组。得到类型: {type(view_data)}")
                    Hs_list.append(view_data.astype(np.float32))
                    print(f"  已加载视图 {i+1} (来自cell)，形状为 {view_data.shape}")
            else:
                raise ValueError(f"Hs对象数组的形状 {Hs_from_mat.shape} 未被处理或不符合预期。")
        
        # Scenario 2: Hs is a single numerical array (e.g., a 2D matrix for one view, or 3D for multiple views)
        elif Hs_from_mat.ndim == 2: # Assumed to be single-view data matrix
            print(f"  检测到Hs为单个2D数值数组 (可能为单视图数据)，形状为: {Hs_from_mat.shape}")
            Hs_list.append(Hs_from_mat.astype(np.float32))
        elif Hs_from_mat.ndim == 3: # Assumed to be (num_views, N, D)
            num_views_in_3d = Hs_from_mat.shape[0]
            print(f"  检测到Hs为3D数值数组，形状为: {Hs_from_mat.shape}。提取 {num_views_in_3d} 个视图。")
            for i in range(num_views_in_3d):
                view_data = Hs_from_mat[i, :, :] # Slicing to get the i-th view
                Hs_list.append(view_data.astype(np.float32))
                print(f"  已加载视图 {i+1} (来自3D数组)，形状为 {view_data.shape}")
        else:
            raise ValueError(f"Hs数值数组的维度 ({Hs_from_mat.ndim}) 不符合预期 (2D或3D) 且非对象数组。")

        if not Hs_list:
            raise ValueError("在Hs变量中未能成功提取任何视图数据。")

        print(f"返回 {len(Hs_list)} 个视图的谱嵌入和形状为 {Y_loaded.shape} 的标签")
        
        # 调整标签从1开始（如果DMCE模型需要）
        # 检查原始DMCE代码是否需要1-based标签
        # ORL原始标签是1-based，DMCE内部acc函数期望1-based, purity_score和NMI评估用0-based
        # load_mat中已转换为0-based, load_hs_mat中暂不转换，DMCE.py中会统一处理
            
        return Hs_list, Y_loaded

    except FileNotFoundError:
        print(f"错误：未找到文件 {path}")
        raise
    except KeyError as e:
        print(f"错误：在.mat文件中缺少预期的键 {e}")
        raise
    except ValueError as e:
        print(f"处理.mat文件中的数据时出错: {e}")
        raise
    except Exception as e:
        print(f"加载 {path} 时发生意外错误: {e}")
        raise










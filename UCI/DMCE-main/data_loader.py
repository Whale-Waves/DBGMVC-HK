import numpy as np
import scipy.io as sio


def load_mat(path):
    """Loads data_X from .mat file containing X1, X2, X3... and Y variables."""
    try:
        data = sio.loadmat(path)
        print(f"Loaded .mat file. Variables found: {list(data.keys())}")

        # Check for label variable Y
        if 'Y' not in data:
            raise ValueError("Variable 'Y' not found in .mat file.")
        Y = np.squeeze(data['Y']) # Squeeze removes redundant dimensions

        # Find feature variables X1, X2, X3...
        X_list = []
        v = 1
        while True:
            view_key = f'X{v}'
            if view_key in data:
                # Ensure data_X is float and 2D (samples x features)
                view_data = data[view_key].astype(np.float32)
                if view_data.ndim != 2:
                     print(f"Warning: Variable '{view_key}' has {view_data.ndim} dimensions, expected 2.")
                     # Attempt to reshape or handle appropriately if necessary
                print(f"  Found and loaded {view_key} with shape {view_data.shape}")
                X_list.append(view_data)
                v += 1
            else:
                break # Stop when Xv is not found

        if not X_list:
            raise ValueError("No feature variables (X1, X2, ...) found in .mat file.")

        # The original DMCE code likely expects X to be a list/tuple of arrays
        # Note: Original code did X = np.squeeze(data_X['X']). This might imply
        # the original .mat had X as a nested cell/object array.
        # Returning a list of arrays is safer for general multi-view handling.
        print(f"Returning {len(X_list)} views and labels with shape {Y.shape}")
        return X_list, Y

    except FileNotFoundError:
        print(f"Error: File not found at {path}")
        raise
    except KeyError as e:
        print(f"Error: Missing expected key {e} in the .mat file at {path}")
        raise
    except ValueError as e:
        print(f"Error processing data_X in .mat file: {e}")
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
        # if np.min(Y_loaded) == 0:
        # print(f"将标签从0开始转换为从1开始，以兼容模型")
        # Y_loaded = Y_loaded + 1
            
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










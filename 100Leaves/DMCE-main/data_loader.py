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
        
        # 100Leaves数据集特殊处理
        if dataset_name == "100LEAVES":
            num_views = X.shape[0]  # 获取视图数量
            print(f"100Leaves dataset detected with {num_views} views")
            for i in range(num_views):
                view_data = X[i, 0]  # 提取视图数据
                view_data = view_data.astype(np.float32)  # 确保是float32类型
                print(f"  Found and loaded view {i+1} with shape {view_data.shape}")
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










import scipy.io as sio
import numpy as np

# 加载数据
data = sio.loadmat('data_X/mfeat_separated.mat')

# 打印键名
print('Keys in the file:', [key for key in data.keys() if not key.startswith('__')])

# 检查X（多视图数据）
print('\nX type:', type(data['X']))
print('X shape:', data['X'].shape)

# 检查每个视图
for i, view in enumerate(data['X'].flatten()):
    print(f'View {i+1} shape:', view.shape)

# 检查y（标签）
print('\ny shape:', data['y'].shape)
print('Unique values in y:', sorted(np.unique(data['y'])))
print('Number of classes:', len(np.unique(data['y']))) 
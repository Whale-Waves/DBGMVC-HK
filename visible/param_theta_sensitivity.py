import matplotlib.pyplot as plt

# 你给出的 θ 列表和对应 ACC
thetas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 2, 3, 4]
accs   = [0.7655, 0.9530, 0.9535, 0.7655, 0.8590, 0.8600,
          0.9545, 0.9550, 0.9545, 0.6760, 0.8690, 0.8625,
          0.7720]

# 把 x 轴当成类别索引
x = list(range(len(thetas)))

plt.figure(figsize=(6,4))
plt.plot(x, accs, marker='o', linestyle='-')
# 把刻度设置为索引，对应标签显示 theta 值
plt.xticks(x, [str(t) for t in thetas], rotation=45)
plt.xlabel('Heat kernel parameter $\\theta$')
plt.ylabel('Clustering ACC (%)')
plt.title('Sensitivity of ACC to $\\theta$ on HW dataset')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('param_theta_sensitivity.png', dpi=300)
plt.show()

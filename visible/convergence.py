import matplotlib.pyplot as plt

# Data from training logs
epochs = [1, 10, 20]
loss_history = [0.0157, 0.0150, 0.0136]
acc_history = [0.1000, 0.9590, 0.9550]

# Create figure and axis for loss
fig, ax1 = plt.subplots()

ax1.plot(epochs, loss_history, marker='o')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Total Loss')
ax1.set_xticks(epochs)
ax1.set_xlim(1, 20)

# Create twin axis for ACC
ax2 = ax1.twinx()
ax2.plot(epochs, [a * 100 for a in acc_history], marker='s')
ax2.set_ylabel('ACC (%)')
ax2.set_ylim(0, 100)

plt.title('Convergence of Total Loss and ACC on HW Dataset')
plt.tight_layout()
plt.savefig('convergence.png')
plt.show()

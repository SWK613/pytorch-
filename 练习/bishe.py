import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Zen Hei', 'Heiti TC']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方框的问题
# 模拟数据（和你原图趋势一致）
epochs = np.arange(0, 100)
# 模拟loss曲线
train_loss = 1.2 * np.exp(-epochs/15) + 0.05 * np.random.randn(len(epochs))/5
val_loss = 0.5 * np.exp(-epochs/20) + 0.03 * np.random.randn(len(epochs))/5
# 模拟dice曲线
val_dice = 0.25 + 0.6 * (1 - np.exp(-epochs/18)) + 0.02 * np.random.randn(len(epochs))

# 创建画布
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

# 绘制Loss曲线
ax1.plot(epochs, train_loss, color='#1f77b4', label='Train Loss', linewidth=2)
ax1.plot(epochs, val_loss, color='#ff4b5c', linestyle='--', label='Val Loss', linewidth=2)
ax1.set_title('(a) 训练与验证 Loss 曲线', fontsize=12, pad=10)
ax1.set_xlabel('迭代轮数 (Epoch)', fontsize=11)
ax1.set_ylabel('Loss', fontsize=11)
ax1.set_ylim(0, 1.2)
ax1.legend(frameon=True, loc='upper right')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# 绘制Dice曲线
ax2.plot(epochs, val_dice, color='#2ca02c', label='Val Dice', linewidth=2)
ax2.set_title('(b) 验证集 Dice 曲线', fontsize=12, pad=10)
ax2.set_xlabel('迭代轮数 (Epoch)', fontsize=11)
ax2.set_ylabel('Dice', fontsize=11)
ax2.set_ylim(0, 1.0)
ax2.legend(frameon=True, loc='lower right')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.tight_layout()
# 保存为矢量格式（.svg/.eps/.pdf）
plt.savefig('training_curves_vector.svg', format='svg', bbox_inches='tight')
plt.show()
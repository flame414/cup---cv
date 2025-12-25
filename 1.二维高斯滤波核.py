import numpy as np
import cv2
import matplotlib.pyplot as plt

def manual_gaussian_kernel(kernel_size, sigma):
    """
    二维高斯滤波核生成
    :param kernel_size: 核大小
    :param sigma: 高斯函数方差
    :return: 归一化后的二维高斯核
    """
    # 核中心坐标
    center = kernel_size // 2
    # 空的核矩阵
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)

    # 遍历每个核位置，计算高斯值
    for x in range(kernel_size):
        for y in range(kernel_size):
            dx = x - center  # x方向到中心的距离
            dy = y - center  # y方向到中心的距离
            gaussian_val = (1 / (2 * np.pi * sigma**2)) * np.exp(-(dx**2 + dy**2) / (2 * sigma**2))
            kernel[x, y] = gaussian_val

    # 核归一化
    kernel = kernel / np.sum(kernel)
    return kernel

# 测试
param_groups = [(3, 1), (5, 0.5), (7, 2)]

# 与OpenCV核的对比
plt.figure(figsize=(15, 10))
for idx, (k_size, sigma) in enumerate(param_groups):
    # 手动生成核
    manual_kernel = manual_gaussian_kernel(k_size, sigma)
    # OpenCV生成一维核，外积得到二维核
    cv1d_kernel = cv2.getGaussianKernel(k_size, sigma)
    cv2d_kernel = cv1d_kernel @ cv1d_kernel.T

    # 绘制手动核
    plt.subplot(3, 2, 2*idx+1)
    plt.imshow(manual_kernel, cmap='gray')
    plt.title(f"hand-gengrate {k_size}x{k_size}, σ={sigma}")
    plt.axis('off')

    # 绘制OpenCV核
    plt.subplot(3, 2, 2*idx+2)
    plt.imshow(cv2d_kernel, cmap='gray')
    plt.title(f"OpenCV-gengrate {k_size}x{k_size}, σ={sigma}")
    plt.axis('off')

plt.tight_layout()
plt.savefig('滤波核.png')  # 保存对比图
plt.show()

print("完成")

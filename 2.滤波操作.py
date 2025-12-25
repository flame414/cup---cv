import numpy as np
import cv2
import matplotlib.pyplot as plt
import os  

def manual_gaussian_kernel(kernel_size, sigma):
    center = kernel_size // 2
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    for x in range(kernel_size):
        for y in range(kernel_size):
            dx = x - center
            dy = y - center
            gaussian_val = (1 / (2 * np.pi * sigma**2)) * np.exp(-(dx**2 + dy**2) / (2 * sigma**2))
            kernel[x, y] = gaussian_val
    kernel = kernel / np.sum(kernel)
    return kernel

def manual_zero_padding(image, pad_size):
    """零填充"""
    h, w = image.shape
    padded_img = np.zeros((h + 2*pad_size, w + 2*pad_size), dtype=np.uint8)
    padded_img[pad_size:h+pad_size, pad_size:w+pad_size] = image
    return padded_img

def manual_gaussian_filter(image, kernel):
    """
    手动实现高斯滤波
    :param image: 输入灰度图
    :param kernel: 已生成的高斯核
    :return: 滤波后的模糊图像
    """
    k_size = kernel.shape[0]
    pad_size = k_size // 2  # 计算需要的填充大小
    padded_img = manual_zero_padding(image, pad_size)  # 零填充
    h, w = image.shape
    output = np.zeros_like(image, dtype=np.float32)  # 输出图像

    # 逐像素卷积计算
    for y in range(h):
        for x in range(w):
            roi = padded_img[y:y+k_size, x:x+k_size]
            output[y, x] = np.sum(roi * kernel)

    output = np.clip(output, 0, 255).astype(np.uint8)
    return output

# 获取py文件所在目录的绝对路径
current_dir = os.path.dirname(os.path.abspath(__file__))

img_path = os.path.join(current_dir, "photo.png")

# 读取图片
img = cv2.imread(img_path, 0)  

# 校验图片是否读取成功
if img is None:
    raise FileNotFoundError(f"未找到图片,请检查：\n1. 图片是否在 {current_dir} 目录下\n2. 图片后缀是否正确")

# 3组参数
param_groups = [(3, 1), (5, 1.5), (7, 2)]

# 可视化结果
plt.figure(figsize=(15, 12))
plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('original（photo）')
plt.axis('off')

for idx, (k_size, sigma) in enumerate(param_groups):
    kernel = manual_gaussian_kernel(k_size, sigma)
    blurred_img = manual_gaussian_filter(img, kernel)
    plt.subplot(2, 3, idx+2)
    plt.imshow(blurred_img, cmap='gray')
    plt.title(f'gaussian_filter {k_size}x{k_size}, σ={sigma}')
    plt.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'gaussian_filter_result.png'))  
plt.show()

print(f"完成")

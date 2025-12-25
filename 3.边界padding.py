import numpy as np
import cv2
import matplotlib.pyplot as plt
import os  

def manual_zero_padding(image, pad_size):
    """零填充"""
    h, w, c = image.shape 
    # 创建填充后的空图像
    padded_img = np.zeros((h + 2*pad_size, w + 2*pad_size, c), dtype=np.uint8)
    # 原图像放入填充图像中心
    padded_img[pad_size:h+pad_size, pad_size:w+pad_size, :] = image
    return padded_img

def manual_reflect_padding(image, pad_size):
    """反射填充"""
    h, w, c = image.shape
    padded_img = np.zeros((h + 2*pad_size, w + 2*pad_size, c), dtype=np.uint8)
    padded_img[pad_size:h+pad_size, pad_size:w+pad_size, :] = image

    # 填充上下边界
    for i in range(pad_size):
        padded_img[i, pad_size:w+pad_size, :] = image[pad_size - i - 1, :, :]  # 上边界
        padded_img[h + pad_size + i, pad_size:w+pad_size, :] = image[h - i - 1, :, :]  # 下边界

    # 填充左右边界
    for i in range(pad_size):
        padded_img[:, i, :] = padded_img[:, 2*pad_size - i - 1, :]  # 左边界
        padded_img[:, w + pad_size + i, :] = padded_img[:, w + pad_size - i - 1, :]  # 右边界
    return padded_img

def manual_replicate_padding(image, pad_size):
    """复制填充"""
    h, w, c = image.shape
    padded_img = np.zeros((h + 2*pad_size, w + 2*pad_size, c), dtype=np.uint8)
    padded_img[pad_size:h+pad_size, pad_size:w+pad_size, :] = image

    # 填充上下边界
    for i in range(pad_size):
        padded_img[i, pad_size:w+pad_size, :] = image[0, :, :]  # 上边界复制第一行
        padded_img[h + pad_size + i, pad_size:w+pad_size, :] = image[-1, :, :]  # 下边界复制最后一行

    # 填充左右边界
    for i in range(pad_size):
        padded_img[:, i, :] = padded_img[:, pad_size, :]  # 左边界复制第一列
        padded_img[:, w + pad_size + i, :] = padded_img[:, w + pad_size - 1, :]  # 右边界复制最后一列
    return padded_img

#  读取图片
current_dir = os.path.dirname(os.path.abspath(__file__))

img_path = os.path.join(current_dir, "photo2.png")

# 读取彩色图
img = cv2.imread(img_path)

# OpenCV读取的彩色图是BGR格式，转成matplotlib显示的RGB格式
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 校验图片是否读取成功
if img is None:
    raise FileNotFoundError(f"未找到photo2图片，请检查：\n1. 图片是否在 {current_dir} 目录下\n2. 图片后缀是否正确")
# =================================

# 设定填充大小
pad_size = 2

# 生成三种padding图像
zero_pad = manual_zero_padding(img, pad_size)
reflect_pad = manual_reflect_padding(img, pad_size)
replicate_pad = manual_replicate_padding(img, pad_size)

# 可视化结果
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.imshow(zero_pad)  
plt.title('Zero Padding')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(reflect_pad)
plt.title('Reflect Padding')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(replicate_pad)
plt.title('Replicate Padding')
plt.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(current_dir, 'padding_comparison_color.png'))
plt.show()

print(f"完成")

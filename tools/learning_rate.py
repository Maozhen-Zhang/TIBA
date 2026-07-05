import math


# 在 main.py 中添加这个函数
def get_lr_cosine_annealing(epoch, total_epochs, lr_max, lr_min=0.0):
    """
    计算当前轮次的余弦退火学习率
    """
    lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * epoch / total_epochs))
    return lr
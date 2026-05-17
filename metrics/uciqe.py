import numpy as np
import math
import cv2

def getUCIQE(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)  # RGB转为HSV
    H, S, V = cv2.split(hsv)
    delta = np.std(H) / 180  # 色度的标准差
    mu = np.mean(S) / 255  # 饱和度的平均值
    # 求亮度对比值
    n, m = np.shape(V)
    number = math.floor(n * m / 100)  # 所需像素的个数
    Maxsum, Minsum = 0, 0
    V1, V2 = V / 255, V / 255

    for i in range(1, number + 1):
        Maxvalue = np.amax(np.amax(V1))
        x, y = np.where(V1 == Maxvalue)
        Maxsum = Maxsum + V1[x[0], y[0]]
        V1[x[0], y[0]] = 0

    top = Maxsum / number

    for i in range(1, number + 1):
        Minvalue = np.amin(np.amin(V2))
        X, Y = np.where(V2 == Minvalue)
        Minsum = Minsum + V2[X[0], Y[0]]
        V2[X[0], Y[0]] = 1

    bottom = Minsum / number

    conl = top - bottom
    ###对比度
    uciqe = 0.4680 * delta + 0.2745 * conl + 0.2576 * mu
    return uciqe

if __name__ == '__main__':
    from PIL import Image
    import os
    from tqdm import tqdm

    path = '/home/adi/Ding_project/SR-master_2/scripts/UIE/checkpoints/LSUI/SQUID_test_results'
    datasets_list = os.listdir(path)
    # for i in datasets_list:
    #     uciqe_avg = 0
    #     file_list = os.listdir(os.path.join(path,i))
    #     for j in file_list:
    #         img_path = os.path.join(path, i, j)
    #         img = inp = Image.open(img_path).convert('RGB')
    #         uciqe_avg += getUCIQE(np.array(img))
    #     print(i,uciqe_avg/len(file_list))

    uicqe_avg = 0
    for i in datasets_list:

        img_path = os.path.join(path, i)
        img = inp = Image.open(img_path).convert('RGB')
        uicqe_avg += getUCIQE(np.array(img))
        print(i )

    print(uicqe_avg/len(datasets_list))
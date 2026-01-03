import numpy as np


# def moving_average_2d(arr, window_size, axis=0):
#     """
#     对二维数组的指定轴应用移动平均。
#     :param arr: 输入的二维数组。
#     :param window_size: 移动平均的窗口大小。
#     :param axis: 应用移动平均的轴。0代表按行，1代表按列。
#     :return: 应用移动平均后的二维数组。
#     """

window_size = 5
axis = 1
arr = np.random.randint(1, 11, size=(8, 10))

print('arr')
for i in arr:
    print(i)

kernel = np.ones(window_size) / window_size
if axis == 0:
    # return
    a = np.array([np.convolve(a, kernel, mode='valid') for a in arr])
    print('a')
    for i in a:
        print(i)
else:
    a = np.array([np.convolve(a, kernel, mode='valid') for a in arr.T]).T
    print('a')
    for i in a:
        print(i)


# if __name__ == '__main__':
#     main()
import numpy as np
import socket
import matplotlib.pyplot as plt
import matplotlib
import threading
import cv2, time
import keyboard
from matplotlib.backends.backend_agg import FigureCanvasAgg

def canToNpint16(canMsg):
    byte_array = bytearray(canMsg)
    dataTemp = np.frombuffer(byte_array,dtype=np.int16)
    return dataTemp

def dataProcessing(dataTemp):
    dataFFT = np.fft.fftshift(np.fft.fft(dataTemp,axis=1),axes=1)
    return dataFFT
def moving_average_filter(signal, window_size):
    window = np.ones(window_size) / window_size
    return np.convolve(signal, window, mode='valid')

def moving_average_2d(arr, window_size, axis=0):
    """
    对二维数组的指定轴应用移动平均。
    :param arr: 输入的二维数组。
    :param window_size: 移动平均的窗口大小。
    :param axis: 应用移动平均的轴。0代表按行，1代表按列。
    :return: 应用移动平均后的二维数组。
    """
    kernel = np.ones(window_size) / window_size
    if axis == 0:
        return np.array([np.convolve(a, kernel, mode='valid') for a in arr])
    else:
        return np.array([np.convolve(a, kernel, mode='valid') for a in arr.T]).T

def cfar(data,Thres):
    data = np.abs(data)
    GataCell = 1
    RefCell = 8
    Acell = GataCell+RefCell
    cfarRanMat = np.zeros(np.shape(data))
    cfarDopMat = np.zeros(np.shape(data))
    dopNum = np.shape(data)[1]
    rangeNum = np.shape(data)[0]
    for ii in range(dopNum):
        data_range = data[:,ii]
        data_range2 = np.hstack((data_range[Acell:0:-1],data_range ,data_range[-2:-2-Acell:-1]))
        for jj in range(rangeNum):
            cut = data_range[jj]
            dataTemp1 = data_range2[jj:jj+RefCell+1]
            dataTemp2 = data_range2[jj+Acell+GataCell+1:jj+Acell*2+1]
            tmp1 = np.sort(dataTemp1)
            tmp2 = np.sort(dataTemp2)
            idx = int(RefCell/2)
            Ref = np.min((tmp1[idx],tmp2[idx]))
            if cut/Ref>=Thres:
                cfarRanMat[jj][ii] = 1
    for ii in range(rangeNum):
        Thres = 10
        GataCell = 1
        RefCell = 8
        Acell = GataCell+RefCell
        data_dop = data[ii,:]
        data_dop2 = np.hstack((data_dop[-Acell:],data_dop ,data_dop[0:Acell]))
        for jj in range(dopNum):
            cut = data_dop[jj]
            dataTemp1 = data_dop2[jj:jj+RefCell+1]
            dataTemp2 = data_dop2[jj+Acell+GataCell+1:jj+Acell*2+1]  
            tmp1 = np.sort(dataTemp1)
            tmp2 = np.sort(dataTemp2)
            idx = int(RefCell/2)
            Ref = np.min((tmp1[idx],tmp2[idx]))
            if cut/Ref>=Thres:
                cfarDopMat[ii][jj] = 1
    cfarMat = np.multiply(cfarRanMat,cfarDopMat)
    
    return cfarMat



# 接收数据的线程函数
def receive_data():
    global dataT1
    global dataCIRs
    global dataCIRs_all
    global dataCIR
    global bufferID
    global dataFrame
    dataFrame = 0
    while True:
        canData, address = udp_socket.recvfrom(4088)
        bufferID = np.frombuffer(canData[0:4],dtype=np.uint32)
        bufferID = np.remainder(bufferID[0]-1,1020)
        
        data = np.frombuffer(canData[4:],dtype=np.int16)
        dataI = data[0::2]
        dataQ = data[1::2]
        dataCIR_t = dataI + 1j*dataQ
        dataCIR = np.append(dataT1[0:bufferID],dataCIR_t[0:1020-bufferID])
        dataCIR = np.reshape(dataCIR,(-1,30))
        dataT1[0:(bufferID+1)] = dataCIR_t[-1-bufferID:]   

        dataCIRs_all  = np.vstack((dataCIRs_all,dataCIR))
        # dataCIRs = np.vstack((dataCIRs,dataCIR))
        dataCIRs = np.vstack((dataCIRs,dataCIR))
        if np.shape(dataCIRs)[0]>2048:
            dataCIRs = dataCIRs[-2048:,:]
        dataFrame = dataFrame + np.shape(dataCIR)[0]

# 处理键盘输入的线程函数
def handle_keyboard_input(file_path):
    global dataCIRs_all
    keyboard.wait('s')
    # 打开文件用于写入二进制数据
    print("Saved!")
    np.save('1205_test.npy', dataCIRs_all)
    

if __name__ == '__main__':
    ip = '192.168.100.243'
    # ip = '127.0.0.1'
    port = 8888
    # 初始化socket，设置为监听状态
    udp_socket   = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    local_address  = ('', 8888)
    udp_socket.bind(local_address)
    # 文件路径
    file_path = 'CIRs.bin'
    # 初始化摄像头
    cap = cv2.VideoCapture(0)
    # plt初始化
    plt.ion()
    figure,ax = plt.subplots(2, 2)

    # 视频录制设置
    # fourcc = cv2.VideoWriter_fourcc(*'XVID')
    # writer = cv2.VideoWriter('output.avi', fourcc, 20.0, (960, 720))

    # 创建接收数据的线程
    receive_thread = threading.Thread(target=receive_data)
    keyboard_thread = threading.Thread(target=handle_keyboard_input,args=(file_path,))

    global dataT1
    global dataCIRs
    global dataCIRs_all
    global bufferID
    global dataFrame
    dataFrame = 0
    bufferID = 0
    dataT1=np.zeros((1020),dtype=complex)
    dataCIRs_all = np.zeros((1,30),dtype=complex)
    dataCIRs = np.zeros((1,30),dtype=complex)
    dataCIR = np.zeros((34,30),dtype=complex)
    oldId = 0
    cfarFlagCounter = 0
    cpdFlag = 0
    frameNum = 0

    # 设置中文字体
    matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 或其他支持中文的字体
    matplotlib.rcParams['axes.unicode_minus'] = False   # 解决负号'-'显示为方块的问题

    # 启动线程
    receive_thread.start()
    keyboard_thread.start()
    ret, frame = cap.read()
    while True:
        # 读取CIR数据
        t0 = time.time()
        if oldId != bufferID and np.shape(dataCIRs)[0]>500:
            dataCIRs_main = dataCIRs.T
            dataCIR_main = dataCIR.T
            oldId = bufferID
            frameNum = frameNum + 1
            
            ax[0,0].cla()
            ax[0,1].cla()
            ax[1,0].cla()
            ax[1,1].cla()

            if ret and np.shape(dataCIRs)[0]>501:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ax[1,1].imshow(frame)
            ret, frame = cap.read()


            dataCIRs_main_average = np.angle(moving_average_2d(dataCIRs_main[:,:],120,0))
            # dataCIRs_main_average = dataCIRs_main
            dataCIRs_main_average_plot = dataCIRs_main_average[16,]
            # ax[0,0].plot(np.abs(dataCIR_main[:,1]))
            ax[0,0].plot(np.abs(dataCIRs_main_average_plot))
            ax[0,0].set_title('时域')
            ax[0,0].set_xlabel('')
            ax[0,0].set_ylabel('Angle')


            dataCIRs_FFT = np.fft.fft(dataCIRs_main_average,axis=1)[:,:np.int16(np.floor((np.shape(dataCIRs_main_average)[1])/2))]
            dataCIRs_FFT[:,0] = 0
            dataCIRs_FFT[:11,:] = 0
            if np.sum(np.abs(dataCIRs_FFT[15,1:7]))>8 or \
                np.sum(np.abs(dataCIRs_FFT[16,1:7]))>8 or \
                np.sum(np.abs(dataCIRs_FFT[17,1:7]))>20 :
                cfarFlagCounter = 50

            
            dataCIR_FFT = dataProcessing((dataCIR_main))
            dataCIR_FFT[:,np.int16(np.floor((np.shape(dataCIR_FFT)[1])/2))] = 0
            ax[0,1].imshow(np.abs(dataCIR_FFT[1:,:]),origin='lower',aspect='auto')

            ax[0,1].set_title('FFT')
            ax[0,1].set_xlabel('fs')
            ax[0,1].set_ylabel('range')
            dataCIR_CFAR = cfar(dataCIR_FFT,6)
            cfarFlag = np.sum(dataCIR_CFAR[12:17,:])
            if cfarFlag > 0:
                cfarFlagCounter = 50
            
            ax[1,0].imshow(np.abs(dataCIR_CFAR[1:,:]),origin='lower',aspect='auto')
            ax[1,0].set_title('CFAR')
            ax[1,0].set_xlabel('fs')
            ax[1,0].set_ylabel('range')
            if cfarFlagCounter > 0:
                plt.suptitle(' CPD:YES!    ' + 'Frame:'+ str(frameNum) + '    dataFrame:' + str(dataFrame))
                cfarFlagCounter = cfarFlagCounter - 1
            else:
                plt.suptitle(' CPD:NO!    ' + 'Frame:'+ str(frameNum) + '    dataFrame:' + str(dataFrame))
            ax[1,0].set_xlabel('多普勒')
            ax[1,0].set_ylabel('距离')
            print(frameNum,dataCIRs_all.shape, cfarFlagCounter,np.sum(np.abs(dataCIRs_FFT[15,1:7])),np.sum(np.abs(dataCIRs_FFT[16,1:7])),np.sum(np.abs(dataCIRs_FFT[17,1:7])))
            t1 = time.time()
            print(t1 - t0)
            # canvas = FigureCanvasAgg(plt.gcf())
            # canvas.draw()
            # w, h = canvas.get_width_height()
            # canvas.draw()
            # buf = np.fromstring(canvas.tostring_rgb(), dtype=np.uint8)
            # buf.shape = (w, h, 3)
            # buf = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)
            # if frameNum > 1:
            #     writer.write(buf)
            plt.pause(0.01)


    # 释放资源
    # cap.release()
    # cv2.destroyAllWindows()

            
        
        

    
    


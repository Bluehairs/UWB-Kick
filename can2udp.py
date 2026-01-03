import socket
import numpy as np
isUdp = False
ip = '127.0.0.1'
ip = 'my.liuss.top'
# ip = '192.168.151.70'
pretime = 0
global datas

datas=np.zeros((65,63))
@onMessage('0x101-0x106',CAN1)
def onMessageEvent(canMsg):
#     times.times_1.setValue(canMsg.getTimestamp())
    global isUdp
    global udpSocket
    global pretime
    global data
    if isUdp == True:
        data = canMsg.getData()
        canID = data[0]
        datas[canID,:] =  (data[1:])
        if canID == 64:
            datass = np.uint8(np.reshape(datas, (1,-1)))
            udp_socket.sendto(bytearray(datass)[0:-7], (ip, 8888)) 
        
@onPreStart 
def onPreStartEvent ():
    writeInfo('工程正在启动')
    
@onPreStop
def onPreStopEvent():
    udp_socket.close()
    writeInfo('工程关闭')
    
@onKey('T')
def onKeyEvent(): 
    global isUdp
    global udp_socket
    if isUdp==False:
        udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        isUdp = not isUdp
        writeInfo('打开UDP')   
    else:
        isUdp = not isUdp
        udp_socket.close()
        writeInfo('关闭UDP')
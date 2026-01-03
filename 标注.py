import sys, datetime
import numpy as np
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtWidgets import *
from PyQt5.QtGui import QIntValidator, QTextCharFormat, QColor, QFont
from os.path import join, exists
import os, time
from data_processor import *
from PyQt5 import QtWidgets


class MyWindow(QMainWindow):
    def __init__(self, parent=None):
        super(MyWindow, self).__init__(parent)
        self.setWindowTitle('kick sensor easylabel')
        self.log_path = "./log/"
        self.resize(1150, 600)
        self.data = None
        self.input_path = None
        self.today = datetime.datetime.today().strftime('%Y_%m_%d')
        self.out_path = None
        self.threshold = 6
        self.range_res = 0.3
        self.doppler_res = 0.137
        self.first_frame = None
        self.stop_frame = None
        self.obj_id = None
        self.obj_name = None
        self.label = None
        self.doppler_bin = []
        self.range_bin = []
        self.period = None
        self.chirp = None
        self.top_k = None
        self.value_threshold = None
        self.use_top_k = False
        self.use_value = False

        # self.data_label = np.loadtxt(r"C:\Users\chengyu.zhou\Desktop\kick sensor\kick sensor algo\dataset\1120\annotation\2023_11_27\data_label.txt")

        self.data_label = None
        self.widget = QWidget()
        self.layout1 = QHBoxLayout()
        self.layout2 = QHBoxLayout()
        self.layout3 = QHBoxLayout()
        self.start_f = QtWidgets.QLineEdit()
        self.end_f = QtWidgets.QLineEdit()
        self.obj_c = QtWidgets.QLineEdit()
        self.doppler_threshold = QtWidgets.QLineEdit()
        self.range_threshold = QtWidgets.QLineEdit()
        self.num_period = QtWidgets.QLineEdit()
        self.num_chirp = QtWidgets.QLineEdit()
        self.start_f.textChanged.connect(self.change_end_frame)
        self.top_k_line = QtWidgets.QLineEdit()
        self.value_line = QtWidgets.QLineEdit()

        self.int_validator_frame = QIntValidator()
        self.int_validator_id = QIntValidator()

        self.read_btn = QtWidgets.QPushButton("read data")
        self.clear_btn = QtWidgets.QPushButton("clear data")
        self.write_cls = QtWidgets.QPushButton("write data")

        self.log_win = QtWidgets.QTextBrowser()
        self.log_layout = QVBoxLayout()
        self.layout = QVBoxLayout()

        self.start_frame = QtWidgets.QLabel("start frame")
        self.end_frame = QtWidgets.QLabel("end frame")
        self.obj_cls = QtWidgets.QLabel("label")
        self.chirp_label = QtWidgets.QLabel("chirp number")
        self.period_label = QtWidgets.QLabel("period number")
        self.doppler_threshold_label = QtWidgets.QLabel("doppler bin threshold")
        self.range_threshold_label = QtWidgets.QLabel("range bin threshold")
        self.top_k_label = QtWidgets.QLabel("top k")
        self.value_label = QtWidgets.QLabel("value threshold")

        self.start_f.setPlaceholderText(">0")
        self.end_f.setPlaceholderText(">0")
        self.obj_c.setPlaceholderText("please input label")
        # self.obj_c.setText("0")
        self.num_chirp.setText("34")
        self.num_chirp.textChanged.connect(self.change_doppler_threshold)
        self.num_chirp.textChanged.connect(self.change_end_frame)
        self.num_period.setText("8")
        self.num_period.textChanged.connect(self.change_end_frame)
        self.doppler_threshold.setPlaceholderText("[4, {:d}]".format(int(self.num_chirp.text()) // 2))
        self.range_threshold.setPlaceholderText("[10, 13]")
        self.doppler_threshold.setText("[4, {:d}]".format(int(self.num_chirp.text()) // 2))
        self.range_threshold.setText("[10, 13]")
        self.top_k_line.setText("50")
        self.value_line.setText("-1")

        self.set_layout()
        self.read_btn.clicked.connect(self.read_data)
        self.write_cls.clicked.connect(self.write_data)
        self.clear_btn.clicked.connect(self.clear_data)

    def change_end_frame(self):
        if self.start_f.text() and self.num_chirp.text() and self.num_period.text():
            self.end_f.setText(str(int(self.start_f.text()) + int(self.num_period.text()) * int(self.num_chirp.text())))

    def change_doppler_threshold(self):
        if self.num_chirp.text():
            self.doppler_threshold.setText("[1, {:d}]".format(int(self.num_chirp.text()) // 2))

    def set_font(self, font_color, font_style, font_size):
        color_format = QTextCharFormat()
        color_format.setForeground(QColor(font_color))
        self.log_win.setCurrentCharFormat(color_format)
        self.log_win.setFontFamily(font_style)
        self.log_win.setFont(QFont(font_style, font_size))
        self.log_win.setOpenExternalLinks(True)

    def set_layout(self):

        self.layout1.addWidget(self.start_frame)
        self.layout1.addWidget(self.end_frame)
        self.layout1.addWidget(self.obj_cls)
        self.layout1.addWidget(self.chirp_label)
        self.layout1.addWidget(self.period_label)
        self.layout1.addWidget(self.doppler_threshold_label)
        self.layout1.addWidget(self.range_threshold_label)
        self.layout1.addWidget(self.top_k_label)
        self.layout1.addWidget(self.value_label)

        self.int_validator_frame.setRange(1, 999999)
        self.int_validator_id.setRange(0, 512)
        self.start_f.setValidator(self.int_validator_frame)
        self.end_f.setValidator(self.int_validator_frame)
        self.obj_c.setValidator(self.int_validator_id)
        self.num_chirp.setValidator(self.int_validator_id)
        self.num_period.setValidator(self.int_validator_id)
        self.top_k_line.setValidator(self.int_validator_id)

        self.layout2.addWidget(self.start_f)
        self.layout2.addWidget(self.end_f)
        self.layout2.addWidget(self.obj_c)
        self.layout2.addWidget(self.num_chirp)
        self.layout2.addWidget(self.num_period)
        self.layout2.addWidget(self.doppler_threshold)
        self.layout2.addWidget(self.range_threshold)
        self.layout2.addWidget(self.top_k_line)
        self.layout2.addWidget(self.value_line)

        self.layout3.addWidget(self.read_btn)
        self.layout3.addWidget(self.write_cls)
        self.layout3.addWidget(self.clear_btn)

        self.log_win.setObjectName("log_win")
        self.log_layout.addWidget(self.log_win)

        self.layout.addLayout(self.layout3)
        self.layout.addLayout(self.layout1)
        self.layout.addLayout(self.layout2)
        self.layout.addLayout(self.log_layout)
        self.widget.setLayout(self.layout)
        self.setCentralWidget(self.widget)

    def write_log(self, font_style, log_string):
        self.set_font(font_style[0], font_style[1], font_style[2])
        self.log_win.append(log_string)
        self.log_win.moveCursor(self.log_win.textCursor().End)
        if not os.path.exists(self.log_path):
            os.makedirs(self.log_path)
        with open(self.log_path + self.today + '_log.txt', "a") as f:
            f.write(log_string)

    def write_data(self):
        status = self.check_vars()
        if status == 1:
            # 如果通过标注文件连续标注， 将data_label读进来
            # for i in range(self.data_label.shape[0]):
            #     self.first_frame = int(self.data_label[i][0])
            #     self.stop_frame = int(self.data_label[i][1])
            #     self.obj_id = int(self.data_label[i][4])

            # 如果通过起始帧间隔连续标注， 设定起始帧
            for i in range(40970, 58276, 17):
                self.first_frame = i
                self.stop_frame = i + self.period * self.chirp#8,34
                self.obj_id = int(self.obj_c.text())

                current_complex_data = self.data[self.first_frame - self.chirp: self.stop_frame - self.chirp]
                processed_data = data_processing(current_complex_data, self.chirp, self.doppler_bin,
                                                 self.range_bin, self.top_k, self.range_res,
                                                 self.doppler_res)
                # (每一帧的特征维度 x 帧数)
                data_info = np.array([self.first_frame, self.stop_frame, self.chirp, self.period, self.obj_id])
                stack_data = np.concatenate([data_info, processed_data], axis=-1)
                self.save_txt(stack_data)
                draw_figure(processed_data, self.out_path, self.first_frame, self.stop_frame,
                            self.obj_id, self.period, self.top_k)
                font_style = ['red', "monospace", 11]
                log_string = '[SUCCESS] 开始帧数:{:<10d} 停止帧数:{:<10d} ' \
                             '标签: {} 写入成功 操作时间: {}\n'.format(self.first_frame, self.stop_frame, self.obj_id,
                                                             datetime.datetime.now())
                self.write_log(font_style, log_string)
                self.first_frame = None
                self.stop_frame = None
                self.obj_id = None
                self.obj_name = None
            # time.sleep(0.5)
        elif status == -1:
            font_style = ['red', "monospace", 11]
            log_string = '[FAILED] 请输入开始帧号 操作时间: {}\n'.format(datetime.datetime.now())
            self.write_log(font_style, log_string)
        elif status == -2:
            font_style = ['red', "monospace", 11]
            log_string = '[FAILED] 请输入标签类型 操作时间: {}\n'.format(datetime.datetime.now())
            self.write_log(font_style, log_string)
        elif status == -3:
            font_style = ['red', "monospace", 11]
            log_string = '[FAILED] 请输入chirp个数 和 周期  操作时间: {}\n'.format(datetime.datetime.now())
            self.write_log(font_style, log_string)
        elif status == -4:
            font_style = ['red', "monospace", 11]
            log_string = '[FAILED] top k和value threshold不能同时为空/不能同时 < 0  操作时间: {}\n'.format(datetime.datetime.now())
            self.write_log(font_style, log_string)
        elif status == -5:
            font_style = ['red', "monospace", 11]
            log_string = '[FAILED] 请输入doppler_bin 和 range_bin阈值  操作时间: {}\n'.format(datetime.datetime.now())
            self.write_log(font_style, log_string)
        elif status == -6:
            font_style = ['red', "monospace", 11]
            log_string = '[FAILED] 请先加载数据  操作时间: {}\n'.format(datetime.datetime.now())
            self.write_log(font_style, log_string)
        elif status == -7:
            font_style = ['red', "monospace", 11]
            log_string = '[FAILED] 开始帧号不得大于数据总长度  操作时间: {}\n'.format(datetime.datetime.now())
            self.write_log(font_style, log_string)

    def save_txt(self, data):
        self.out_path = os.path.dirname(self.input_path) + '/annotation/' + self.today
        os.makedirs(self.out_path) if not exists(self.out_path) else None
        with open(self.out_path + "/data_label_{}.txt".format(self.top_k), "a") as f:
            np.savetxt(f, data.reshape(1, -1), fmt='%.5f')

    def read_data(self):
        self.input_path, _ = QFileDialog.getOpenFileName(self, '选择文件', " ", '文件类型(*.npy)', './')
        if self.input_path == "":
            font_style = ['red', "monospace", 11]
            log_string = '[FAILED] 未选择文件 操作时间: {}\n'.format(datetime.datetime.now())
            self.write_log(font_style, log_string)
        else:
            self.data = np.load(self.input_path)
            font_style = ['red', "monospace", 11]
            log_string = '[SUCCESS] {} 读取成功 操作时间: {}\n'.format(self.input_path, datetime.datetime.now())
            self.write_log(font_style, log_string)

    def check_vars(self):
        status = 1
        if self.start_f.text() == '':
            status = -1
            return status
        else:
            self.first_frame = int(self.start_f.text())
            self.stop_frame = int(self.end_f.text())

        if self.obj_c.text() == '':
            status = -2
            return status
        else:
            self.obj_id = int(self.obj_c.text())
        if self.num_chirp.text() == '':
            status = -3
            return status
        else:
            self.chirp = int(self.num_chirp.text())
        if self.num_period.text() == '':
            status = -3
        else:
            self.period = int(self.num_period.text())
        if self.top_k_line.text() == '' and self.value_line.text() == '':
            status = -4
            return status
        else:
            self.top_k = int(self.top_k_line.text())

        if self.doppler_threshold.text() == '':
            status = -5
            return status
        else:
            self.doppler_bin = eval(self.doppler_threshold.text())

        if self.range_threshold.text() == '':
            status = -5
            return status
        else:
            self.range_bin = eval(self.range_threshold.text())
        if self.data is None:
            status = -6
            return status
        if self.first_frame > self.data.shape[0]:
            status = -7

        return status

    def clear_data(self):
        self.data = []
        font_style = ['red', "monospace", 11]
        log_string = '[SUCCESS] 已将npy数据清除，请重新读取npy数据 操作时间: {}\n'.format(datetime.datetime.now())
        self.write_log(font_style, log_string)

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    main_win = MyWindow()
    main_win.show()
    sys.exit(app.exec_())
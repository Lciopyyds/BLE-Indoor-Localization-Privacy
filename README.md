# 项目结构说明

```
BLE-Indoor-Localization-Privacy/
│
├─ code/
│  ├─ ble_privacy_loc.py
│  │   └─ 项目主程序：实现 BLE RSSI 指纹定位、
│      │   隐私噪声注入以及实验评估流程
│  └─ requirements.txt
│      └─ Python 运行所需的依赖库列表
│
├─ data/
│  └─ ble_data.csv
│      └─ BLE RSSI 指纹数据文件，
│          包含 sample_id、坐标位置、设备标识和 RSSI 值
│
├─ results/
│  ├─ results.json
│  │   └─ 实验的定量结果，
│      │   包括不同隐私预算 ε 下的定位误差和噪声幅度
│  ├─ tradeoff.png
│  │   └─ 定位精度与隐私保护之间的权衡曲线
│  └─ tradeoff_noise.png
│      └─ 不同隐私预算下噪声强度变化曲线
│
├─ report/
│  ├─ BLE_Indoor_Localization_Privacy.docx
│  │   └─ 课程项目实验报告正文
│  └─ report.assets/
│      └─ 报告中使用的实验结果图像
│
└─ README.md
    └─ 项目说明与使用说明

```

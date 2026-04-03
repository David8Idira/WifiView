# WiFi CSI 硬件适配指南

## 概述

RuView 支持市面上所有主流 WiFi 硬件设备。本指南详细介绍支持的硬件列表、安装配置方法和故障排除。

---

## 支持的硬件矩阵

### Full CSI 支持（完整 CSI 提取）

| 硬件类别 | 型号示例 | CSI 类型 | 子载波数 | 天线数 | Linux CSI |
|----------|----------|----------|----------|--------|----------|
| **Intel WiFi** | 5300, 7260, 8260 | Full CSI | 56 | 3 | ✓ |
| **Intel WiFi 6/6E/7** | AX200, AX201, AX211, BE200 | Full CSI | 56 | 2-3 | ✓ |
| **Atheros ath9k** | AR9580 | Full CSI | 56 | 2 | ✓ |
| **Atheros ath10k** | QCA9880, QCA9887, QCA9888 | Full CSI | 56-128 | 3-4 | ✓ |
| **ESP32 系列** | ESP32, ESP32-S3, ESP32-C6 | Full CSI | 56 | 1-2 | ✓ |

### RSSI Only 支持（仅存在感测）

| 硬件类别 | 型号示例 | CSI 类型 | 能力 |
|----------|----------|----------|------|
| MediaTek | MT7921, MT7922, MT7925 | RSSI Only | 存在检测 |
| Realtek | RTL8822CE, RTL8852AE, RTL8812AU | RSSI Only | 存在检测 |
| Broadcom | BCM4366, BCM4387 | RSSI Only | 存在检测 |
| Qualcomm | QCA6174, QCA9377 | RSSI Only | 存在检测 |
| USB WiFi 适配器 | 大多数 USB 网卡 | RSSI Only | 存在检测 |

---

## 硬件详细说明

### 1. Intel WiFi 网卡

**推荐型号：**
- Intel WiFi 6 AX200 (最佳性价比)
- Intel WiFi 6E AX211
- Intel WiFi 7 BE200

**驱动：** `iwlwifi`

**配置步骤：**

```bash
# 1. 检查网卡
lspci | grep -i intel | grep -i wire

# 2. 加载驱动
sudo modprobe iwlwifi

# 3. 检查接口
iw dev

# 4. 设置监控模式
sudo ip link set wlan0 down
sudo iw wlan0 set type monitor
sudo ip link set wlan0 up
```

**CSI 提取：** 需要启用 `iwlwifi` 驱动中的 CSI 支持

### 2. Atheros WiFi 网卡

**推荐型号：**
- TP-Link TL-WDN4800 (AR9580)
- Atheros QCA9880-based cards

**驱动：** `ath9k` (2.4GHz), `ath10k` (5GHz)

**配置步骤：**

```bash
# 1. 检查网卡
lspci | grep -i atheros

# 2. 加载驱动
sudo modprobe ath9k
# 或
sudo modprobe ath10k

# 3. 启用 CSI (需要特殊固件)
# Atheros CSI Tool 固件
```

### 3. ESP32 系列

**推荐型号：**
- ESP32-S3 (推荐)
- ESP32-C6 (支持 5GHz)

**连接方式：** UDP, TCP, 或 UART

**配置步骤：**

```python
from v1.src.hardware.universal_adapter import ESP32CSIExtractor

config = {
    'esp_type': 'esp32-s3',
    'connection': 'udp',  # udp, tcp, uart
    'host': '192.168.4.1',
    'port': 5005
}

extractor = ESP32CSIExtractor(config)
await extractor.start()
```

---

## 通用硬件适配器

### 自动检测

```python
from v1.src.hardware.universal_adapter import UniversalHardwareAdapter

# 自动检测并初始化
adapter = UniversalHardwareAdapter({
    'mode': 'auto',           # auto, intel, atheros, esp32, rssi, sim
    'fallback_to_rssi': True
})

await adapter.initialize()

# 获取检测到的硬件
detected = adapter.get_detected_hardware()
for hw in detected:
    print(f"{hw.name} - {hw.capability.value}")

# 获取 CSI 数据
csi = await adapter.get_csi()
```

### 硬件检测工具

```bash
# 查看支持的硬件矩阵
python v1/test_hardware_adapter.py
```

### 手动选择硬件

```python
# 强制使用 Intel 网卡
adapter = UniversalHardwareAdapter({'mode': 'intel'})

# 强制使用 ESP32
adapter = UniversalHardwareAdapter({
    'mode': 'esp32',
    'host': '192.168.1.100',
    'port': 5005
})

# 仅使用 RSSI
adapter = UniversalHardwareAdapter({'mode': 'rssi'})

# 使用模拟数据（无硬件）
adapter = UniversalHardwareAdapter({'mode': 'sim'})
```

---

## 硬件能力对比

| 能力 | Full CSI (Intel/Atheros/ESP32) | RSSI Only | 模拟模式 |
|------|----------------------------------|-----------|----------|
| **姿态估计** | ✓ 完整 17 关键点 | ✗ | ✓ 基础 |
| **呼吸检测** | ✓ 6-30 BPM | ✗ | ✓ |
| **心率检测** | ✓ 40-120 BPM | ✗ | ✓ |
| **存在感测** | ✓ < 1ms 延迟 | ✓ 粗略 | ✓ |
| **穿墙感知** | ✓ 最高 5m | ✗ | ✓ |
| **多人物跟踪** | ✓ 3-5 人 | ✗ | ✓ 基础 |
| **硬件要求** | 需要特定网卡 | 任意 WiFi | 无 |

---

## 安装和配置

### 方式 1: Docker (推荐)

```bash
# 使用模拟数据测试
docker run -p 3000:3000 ruvnet/wifi-densepose:latest

# 使用 RSSI 模式
docker run -e CSI_SOURCE=wifi -p 3000:3000 ruvnet/wifi-densepose:latest
```

### 方式 2: Python 源代码

```bash
cd /root/workspace/RuView/v1

# 安装依赖
pip install numpy scipy

# 运行硬件检测
python test_hardware_adapter.py
```

### 方式 3: Rust 源代码

```bash
cd /root/workspace/RuView/rust-port/wifi-densepose-rs

# 编译
cargo build --release

# 运行测试
cargo test --workspace
```

---

## 故障排除

### 问题 1: 找不到 WiFi 接口

```bash
# 检查网络接口
ip link show
iw dev

# 检查驱动加载
lsmod | grep -E "iwl|ath|rtw|mt76"
```

### 问题 2: Intel 网卡 CSI 提取失败

```bash
# 启用 CSI 支持
echo 1 | sudo tee /sys/kernel/debug/iwlwifi/iwlwifi.*/csi_enabled

# 或使用 iwlctl
iwlwifi csi enabled
```

### 问题 3: Atheros 网卡需要特殊固件

Atheros 网卡需要安装 Atheros CSI Tool 固件：
- 下载地址：https://github.com/xuwan1995/Atheros-CSI-Tool
- 按照文档刷入固件

### 问题 4: ESP32 连接失败

```python
# 检查网络连接
ping 192.168.4.1

# 检查端口
netstat -tuln | grep 5005
```

---

## 硬件推荐

### 最佳性价比 (CSI 完整支持)
- **ESP32-S3** (~$9) - 最佳入门选择
- **Intel AX200** (~$30) - 笔记本用户推荐

### 最佳性能
- **Intel BE200** - WiFi 7, 最新技术
- **Atheros QCA9898** - 最高 4x4 MIMO

### 开发/测试
- **模拟模式** - 无需硬件
- **ESP32-S3** - 便宜且功能完整

---

## 硬件能力说明

### 子载波数 (Subcarriers)
- 56: 标准 20MHz 信道
- 128: 40MHz 或 80MHz 信道
- 256: 160MHz 信道

### 天线数 (Antennas)
- 1: 单输入
- 2: MIMO 2x2
- 3: MIMO 3x3 (Intel 5300)
- 4: MIMO 4x4

### 采样率
- 1000Hz: 高速采集
- 100Hz: 标准采集
- 10Hz: RSSI 模式

---

## 下一步

1. 根据您的硬件选择合适的配置
2. 运行 `test_hardware_adapter.py` 验证检测
3. 参考用户指南配置实时采集
4. 如遇问题，参考故障排除章节

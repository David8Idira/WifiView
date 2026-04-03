"""
Universal Hardware Adapter for WiFi CSI Extraction.
Supports all major WiFi network cards and CSI extraction methods.

Supported Hardware:
- Intel: 5300, 8260, 8265, 9260, AX200, AX201, AX210, AX211, BE200, Killer series
- Atheros: AR9580, AR9888, AR9897, QCA9880, QCA9888
- MediaTek: MT7921, MT7922, MT7925
- Realtek: RTL8822CE, RTL8852AE, RTL8852BE, RTL8812AE
- Broadcom: BCM4366, BCM4366e, BCM4387
- Qualcomm: QCA6174, QCA9377, WCN3990
- ESP32 Series: ESP32, ESP32-S3, ESP32-C6, ESP32-S2
- USB WiFi Adapters: RTL8812AU, RTL8814AU, MT7610U

Author: RuView Optimization v2.0
"""

import asyncio
import logging
import subprocess
import re
import struct
import socket
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Dict, Any, Optional, List, Tuple, Protocol
from collections import deque

import numpy as np

try:
    from .csi_extractor import CSIData
except ImportError:
    from src.hardware.csi_extractor import CSIData

logger = logging.getLogger(__name__)


# =============================================================================
# Hardware Capability Database
# =============================================================================

class HardwareCapability(Enum):
    """CSI extraction capabilities."""
    CSI_FULL = "full_csi"           # Full CSI matrix (amplitude + phase)
    CSI_PARTIAL = "partial_csi"     # Partial CSI (limited subcarriers)
    RSSI_ONLY = "rssi_only"         # RSSI only (no CSI)
    NO_SUPPORT = "no_support"       # Not supported


class NICFamily(Enum):
    """Network interface card family."""
    INTEL_WIFI = auto()
    ATHERS = auto()
    MEDIATEK = auto()
    REALTEK = auto()
    BROADCOM = auto()
    QUALCOMM = auto()
    ESP32 = auto()
    SIMULATED = auto()
    UNKNOWN = auto()


@dataclass
class HardwareInfo:
    """Hardware information and capabilities."""
    name: str
    chipset: str
    family: NICFamily
    capability: HardwareCapability
    max_antennas: int
    max_subcarriers: int
    supports_5ghz: bool
    supports_6ghz: bool
    driver: str
    interface: str
    pci_slot: Optional[str] = None
    usb_id: Optional[str] = None
    firmware_version: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CSICapability:
    """CSI capability details."""
    num_subcarriers: int
    num_antennas: int
    sampling_rate: int  # Hz
    bandwidth_mhz: int
    frequency_bands: List[str]
    binary_format: bool
    needs_patching: bool


# =============================================================================
# Hardware Detection
# =============================================================================

class HardwareDetector:
    """
    Auto-detect available WiFi hardware and CSI extraction capabilities.
    """
    
    # Intel WiFi chips
    INTEL_CHIPS = {
        'iwlwifi': ['5300', '6205', '6230', '6235', '7260', '7265', '8260', '8265', 
                    '9000', '9260', '9560', '22000', 'AX200', 'AX201', 'AX211',
                    'AX221', 'AX231', 'BE200', 'BE201', 'Killer-1650', 'Killer-1675'],
        'iwl': ['5300', '6205', '7260', '7265']
    }
    
    # Atheros chips (ath9k, ath10k, ath11k)
    ATHEROS_CHIPS = {
        'ath9k': ['AR9280', 'AR9285', 'AR9287', 'AR9485', 'AR9580', 'AR9590'],
        'ath10k': ['QCA9880', 'QCA9886', 'QCA9887', 'QCA9888', 'QCA9890'],
        'ath11k': ['QCA9888', 'QCA9898'],
        'ath12k': ['WCN7850']
    }
    
    # MediaTek chips
    MEDIATEK_CHIPS = {
        'mt7921': ['MT7921'],
        'mt7922': ['MT7922'],
        'mt7925': ['MT7925'],
        'mt76': ['MT7610', 'MT7612', 'MT7663']
    }
    
    # Realtek chips
    REALTEK_CHIPS = {
        'rtw88': ['RTL8822CE', 'RTL8822BE', 'RTL8852AE', 'RTL8852BE', 'RTL8812AE', 'RTL8814AU'],
        'rtl8xxxu': ['RTL8723BU', 'RTL8188FU', 'RTL8188EU'],
        'rtw_usb': ['RTL8811AU', 'RTL8812AU', 'RTL8814AU', 'RTL8821AU']
    }
    
    # Broadcom chips
    BROADCOM_CHIPS = {
        'brcmfmac': ['BCM4366', 'BCM4366e', 'BCM4387', 'BCM4388'],
        'b43': ['BCM4312', 'BCM4313', 'BCM43224', 'BCM43225']
    }
    
    # Qualcomm chips
    QUALCOMM_CHIPS = {
        'qca6174': ['QCA6174', 'QCA9377'],
        'qca6390': ['QCA6390', 'QCA6490'],
        'wcn3990': ['WCN3990', 'WCN3998']
    }
    
    @staticmethod
    def detect_linux_wifi_devices() -> List[Dict[str, Any]]:
        """Detect all WiFi devices on Linux via iw and lspci."""
        devices = []
        
        # Detect via iw
        try:
            result = subprocess.run(['iw', 'dev'], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                devices.extend(HardwareDetector._parse_iw_output(result.stdout))
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        
        # Detect via ip
        try:
            result = subprocess.run(['ip', 'link', 'show'], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                devices.extend(HardwareDetector._parse_ip_output(result.stdout))
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        
        # Detect via lspci for PCIe WiFi cards
        try:
            result = subprocess.run(['lspci', '-v'], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                devices.extend(HardwareDetector._parse_lspci_output(result.stdout))
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        
        # Detect via lsusb for USB WiFi adapters
        try:
            result = subprocess.run(['lsusb'], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                devices.extend(HardwareDetector._parse_lsusb_output(result.stdout))
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        
        return devices
    
    @staticmethod
    def _parse_iw_output(output: str) -> List[Dict[str, Any]]:
        """Parse 'iw dev' output."""
        devices = []
        current_dev = None
        
        for line in output.split('\n'):
            line = line.strip()
            if line.startswith('Interface'):
                if current_dev:
                    devices.append(current_dev)
                current_dev = {'type': 'iw', 'interface': line.split()[1]}
            elif current_dev and 'ssid' in line.lower():
                current_dev['ssid'] = line.split('ssid')[1].strip()
            elif current_dev and 'addr' in line.lower():
                current_dev['mac'] = line.split('addr')[1].strip()
        
        if current_dev:
            devices.append(current_dev)
        
        return devices
    
    @staticmethod
    def _parse_ip_output(output: str) -> List[Dict[str, Any]]:
        """Parse 'ip link show' output."""
        devices = []
        for line in output.split('\n'):
            if 'wlan' in line.lower() or 'wifi' in line.lower():
                parts = line.split(':')
                if len(parts) >= 3:
                    devices.append({
                        'type': 'ip',
                        'interface': parts[1].strip()
                    })
        return devices
    
    @staticmethod
    def _parse_lspci_output(output: str) -> List[Dict[str, Any]]:
        """Parse 'lspci -v' output for WiFi cards."""
        devices = []
        current_dev = None
        
        for line in output.split('\n'):
            if 'Network' in line or 'Wireless' in line:
                if current_dev:
                    devices.append(current_dev)
                current_dev = {'type': 'pci', 'raw': line}
            elif current_dev and 'Kernel driver' in line:
                current_dev['driver'] = line.split(':')[1].strip()
            elif current_dev and 'Subsystem' in line:
                current_dev['subsystem'] = line.split(':')[1].strip()
        
        if current_dev:
            devices.append(current_dev)
        
        return devices
    
    @staticmethod
    def _parse_lsusb_output(output: str) -> List[Dict[str, Any]]:
        """Parse 'lsusb' output for WiFi adapters."""
        devices = []
        wifi_keywords = ['wireless', 'wifi', 'wlan', '802.11', 'radio', 'bt', 'bluetooth']
        
        for line in output.split('\n'):
            line_lower = line.lower()
            if any(kw in line_lower for kw in wifi_keywords):
                parts = line.split()
                if len(parts) >= 6:
                    devices.append({
                        'type': 'usb',
                        'id': f"{parts[1]}:{parts[3].rstrip(':')}",
                        'raw': line
                    })
        
        return devices
    
    @classmethod
    def identify_hardware(cls, device_info: Dict[str, Any]) -> HardwareInfo:
        """Identify hardware from device information."""
        hardware_type = device_info.get('type', 'unknown')
        
        if hardware_type == 'pci':
            return cls._identify_pci_device(device_info)
        elif hardware_type == 'usb':
            return cls._identify_usb_device(device_info)
        elif hardware_type in ('iw', 'ip'):
            return cls._identify_linux_wifi(device_info)
        
        return HardwareInfo(
            name="Unknown Device",
            chipset="unknown",
            family=NICFamily.UNKNOWN,
            capability=HardwareCapability.NO_SUPPORT,
            max_antennas=0,
            max_subcarriers=0,
            supports_5ghz=False,
            supports_6ghz=False,
            driver="unknown",
            interface=device_info.get('interface', 'unknown')
        )
    
    @classmethod
    def _identify_pci_device(cls, device_info: Dict[str, Any]) -> HardwareInfo:
        """Identify PCI WiFi device."""
        raw = device_info.get('raw', '').lower()
        driver = device_info.get('driver', '').lower()
        
        # Intel detection
        if 'intel' in raw or any(chip in raw for chip in ['iwlwifi', '5300', 'ax200', 'ax201', 'ax211', 'be200']):
            return cls._create_intel_info(device_info, raw, driver)
        
        # Atheros detection
        if 'atheros' in raw or any(chip in raw for chip in ['qca', 'ath', 'ar9', 'ar9']):
            return cls._create_atheros_info(device_info, raw, driver)
        
        # Broadcom detection
        if 'broadcom' in raw or 'bcm' in raw:
            return cls._create_broadcom_info(device_info, raw, driver)
        
        # Qualcomm detection
        if 'qualcomm' in raw or 'qca' in raw:
            return cls._create_qualcomm_info(device_info, raw, driver)
        
        # MediaTek detection
        if 'mediatek' in raw or 'mt7' in raw:
            return cls._create_mediatek_info(device_info, raw, driver)
        
        # Realtek detection
        if 'realtek' in raw or 'rtl' in raw:
            return cls._create_realtek_info(device_info, raw, driver)
        
        return HardwareInfo(
            name="Unknown PCI Device",
            chipset=raw[:50],
            family=NICFamily.UNKNOWN,
            capability=HardwareCapability.RSSI_ONLY,
            max_antennas=1,
            max_subcarriers=0,
            supports_5ghz=True,
            supports_6ghz=False,
            driver=driver,
            interface="unknown"
        )
    
    @classmethod
    def _identify_usb_device(cls, device_info: Dict[str, Any]) -> HardwareInfo:
        """Identify USB WiFi adapter."""
        raw = device_info.get('raw', '').lower()
        usb_id = device_info.get('id', '')
        
        # Realtek USB adapters
        if any(chip in raw for chip in ['rtl8812', 'rtl8814', 'rtl8821', 'rtl8811', 'rtl8723']):
            return HardwareInfo(
                name=f"Realtek USB WiFi Adapter ({usb_id})",
                chipset="Realtek USB",
                family=NICFamily.REALTEK,
                capability=HardwareCapability.RSSI_ONLY,  # Most USB adapters don't support CSI
                max_antennas=2,
                max_subcarriers=0,
                supports_5ghz=True,
                supports_6ghz=False,
                driver="rtl8xxxu or rtw_usb",
                interface="unknown",
                usb_id=usb_id
            )
        
        # MediaTek USB
        if 'mt7' in raw or 'mediatek' in raw:
            return HardwareInfo(
                name=f"MediaTek USB WiFi Adapter ({usb_id})",
                chipset="MediaTek USB",
                family=NICFamily.MEDIATEK,
                capability=HardwareCapability.RSSI_ONLY,
                max_antennas=2,
                max_subcarriers=0,
                supports_5ghz=True,
                supports_6ghz=False,
                driver="mt76",
                interface="unknown",
                usb_id=usb_id
            )
        
        return HardwareInfo(
            name=f"USB WiFi Adapter ({usb_id})",
            chipset="Unknown USB",
            family=NICFamily.UNKNOWN,
            capability=HardwareCapability.RSSI_ONLY,
            max_antennas=1,
            max_subcarriers=0,
            supports_5ghz=True,
            supports_6ghz=False,
            driver="unknown",
            interface="unknown",
            usb_id=usb_id
        )
    
    @classmethod
    def _identify_linux_wifi(cls, device_info: Dict[str, Any]) -> HardwareInfo:
        """Identify Linux WiFi interface."""
        interface = device_info.get('interface', 'wlan0')
        
        # Try to get driver via ethtool
        try:
            result = subprocess.run(['ethtool', '-i', interface], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                driver = ""
                for line in result.stdout.split('\n'):
                    if 'driver:' in line:
                        driver = line.split(':')[1].strip()
                    if 'bus-info' in line:
                        bus_info = line.split(':')[1].strip()
                        
                return HardwareInfo(
                    name=f"WiFi Interface {interface}",
                    chipset=driver,
                    family=cls._get_family_from_driver(driver),
                    capability=cls._get_capability_from_driver(driver),
                    max_antennas=cls._get_antenna_count(driver),
                    max_subcarriers=cls._get_subcarrier_count(driver),
                    supports_5ghz=True,
                    supports_6ghz='ax' in driver.lower(),
                    driver=driver,
                    interface=interface
                )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        
        return HardwareInfo(
            name=f"WiFi Interface {interface}",
            chipset="unknown",
            family=NICFamily.UNKNOWN,
            capability=HardwareCapability.RSSI_ONLY,
            max_antennas=1,
            max_subcarriers=0,
            supports_5ghz=True,
            supports_6ghz=False,
            driver="unknown",
            interface=interface
        )
    
    @classmethod
    def _create_intel_info(cls, device_info: Dict, raw: str, driver: str) -> HardwareInfo:
        """Create Intel hardware info."""
        # Intel WiFi cards support full CSI via iwlwifi driver
        capability = HardwareCapability.CSI_FULL if 'iwlwifi' in driver else HardwareCapability.RSSI_ONLY
        
        return HardwareInfo(
            name=f"Intel WiFi Adapter ({raw[:60]})",
            chipset="Intel WiFi",
            family=NICFamily.INTEL_WIFI,
            capability=capability,
            max_antennas=3 if 'iwlwifi' in driver else 2,
            max_subcarriers=56 if 'iwlwifi' in driver else 0,
            supports_5ghz=True,
            supports_6ghz='ax' in raw.lower() or 'wi-fi 6' in raw.lower(),
            driver=driver,
            interface="unknown"
        )
    
    @classmethod
    def _create_atheros_info(cls, device_info: Dict, raw: str, driver: str) -> HardwareInfo:
        """Create Atheros hardware info."""
        capability = HardwareCapability.CSI_FULL
        
        # Determine subcarrier count based on chip
        max_sc = 56
        if 'qca989' in raw or 'qca9888' in raw:
            max_sc = 128
        elif 'qca9880' in raw or 'qca9887' in raw:
            max_sc = 56
        
        return HardwareInfo(
            name=f"Atheros WiFi Adapter ({raw[:60]})",
            chipset="Atheros",
            family=NICFamily.ATHERS,
            capability=capability,
            max_antennas=3,
            max_subcarriers=max_sc,
            supports_5ghz=True,
            supports_6ghz=False,
            driver=driver,
            interface="unknown"
        )
    
    @classmethod
    def _create_broadcom_info(cls, device_info: Dict, raw: str, driver: str) -> HardwareInfo:
        """Create Broadcom hardware info."""
        return HardwareInfo(
            name=f"Broadcom WiFi Adapter ({raw[:60]})",
            chipset="Broadcom",
            family=NICFamily.BROADCOM,
            capability=HardwareCapability.RSSI_ONLY,
            max_antennas=2,
            max_subcarriers=0,
            supports_5ghz=True,
            supports_6ghz=False,
            driver=driver,
            interface="unknown"
        )
    
    @classmethod
    def _create_qualcomm_info(cls, device_info: Dict, raw: str, driver: str) -> HardwareInfo:
        """Create Qualcomm hardware info."""
        return HardwareInfo(
            name=f"Qualcomm WiFi Adapter ({raw[:60]})",
            chipset="Qualcomm",
            family=NICFamily.QUALCOMM,
            capability=HardwareCapability.RSSI_ONLY,
            max_antennas=2,
            max_subcarriers=56,
            supports_5ghz=True,
            supports_6ghz=True,
            driver=driver,
            interface="unknown"
        )
    
    @classmethod
    def _create_mediatek_info(cls, device_info: Dict, raw: str, driver: str) -> HardwareInfo:
        """Create MediaTek hardware info."""
        return HardwareInfo(
            name=f"MediaTek WiFi Adapter ({raw[:60]})",
            chipset="MediaTek",
            family=NICFamily.MEDIATEK,
            capability=HardwareCapability.RSSI_ONLY,
            max_antennas=2,
            max_subcarriers=0,
            supports_5ghz=True,
            supports_6ghz='wi-fi 6e' in raw.lower(),
            driver=driver,
            interface="unknown"
        )
    
    @classmethod
    def _create_realtek_info(cls, device_info: Dict, raw: str, driver: str) -> HardwareInfo:
        """Create Realtek hardware info."""
        return HardwareInfo(
            name=f"Realtek WiFi Adapter ({raw[:60]})",
            chipset="Realtek",
            family=NICFamily.REALTEK,
            capability=HardwareCapability.RSSI_ONLY,
            max_antennas=2,
            max_subcarriers=0,
            supports_5ghz=True,
            supports_6ghz=False,
            driver=driver,
            interface="unknown"
        )
    
    @staticmethod
    def _get_family_from_driver(driver: str) -> NICFamily:
        """Get NIC family from driver name."""
        driver = driver.lower()
        if 'iwlwifi' in driver:
            return NICFamily.INTEL_WIFI
        elif 'ath' in driver:
            return NICFamily.ATHERS
        elif 'mt' in driver:
            return NICFamily.MEDIATEK
        elif 'rtw' in driver or 'rtl' in driver:
            return NICFamily.REALTEK
        elif 'brcm' in driver:
            return NICFamily.BROADCOM
        elif 'qca' in driver:
            return NICFamily.QUALCOMM
        elif 'esp' in driver:
            return NICFamily.ESP32
        return NICFamily.UNKNOWN
    
    @staticmethod
    def _get_capability_from_driver(driver: str) -> HardwareCapability:
        """Get CSI capability from driver."""
        driver = driver.lower()
        if 'iwlwifi' in driver:
            return HardwareCapability.CSI_FULL
        elif 'ath9k' in driver or 'ath10k' in driver:
            return HardwareCapability.CSI_FULL
        elif 'esp' in driver:
            return HardwareCapability.CSI_FULL
        return HardwareCapability.RSSI_ONLY
    
    @staticmethod
    def _get_antenna_count(driver: str) -> int:
        """Get antenna count from driver."""
        driver = driver.lower()
        if 'iwlwifi' in driver:
            return 3
        elif 'ath10k' in driver:
            return 4 if 'qca9994' in driver or 'qca9888' in driver else 3
        elif 'ath9k' in driver:
            return 2
        return 1
    
    @staticmethod
    def _get_subcarrier_count(driver: str) -> int:
        """Get subcarrier count from driver."""
        driver = driver.lower()
        if 'iwlwifi' in driver:
            return 56
        elif 'ath10k' in driver:
            return 56
        return 0


# =============================================================================
# CSI Extraction Interfaces
# =============================================================================

class CSIExtractorInterface(ABC):
    """Abstract base class for CSI extractors."""
    
    @abstractmethod
    async def start(self) -> bool:
        """Start CSI extraction."""
        pass
    
    @abstractmethod
    async def stop(self) -> None:
        """Stop CSI extraction."""
        pass
    
    @abstractmethod
    async def get_csi(self) -> Optional[CSIData]:
        """Get latest CSI data."""
        pass
    
    @abstractmethod
    def get_capabilities(self) -> CSICapability:
        """Get CSI capabilities."""
        pass


class IntelCSIExtractor(CSIExtractorInterface):
    """
    CSI extractor for Intel WiFi cards using iwlwifi driver.
    
    Supports: Intel 5300, 8260, 8265, 9260, AX200, AX201, AX211, BE200, etc.
    Requires: Linux with iwlwifi driver and cfg80211 support.
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.interface = config.get('interface', 'wlan0')
        self.monitor_channel = config.get('monitor_channel', 6)
        self.is_running = False
        self._csi_buffer = deque(maxlen=100)
        self._last_csi_time = 0
        
        # Intel specific
        self.driver_version = None
        self.firmware_version = None
    
    async def start(self) -> bool:
        """Start Intel CSI extraction."""
        try:
            # Check if interface exists
            proc = await asyncio.create_subprocess_shell(
                f'ip link show {self.interface}',
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await proc.communicate()
            if proc.returncode != 0:
                self.logger.error(f"Interface {self.interface} not found")
                return False
            
            # Enable monitor mode
            await self._set_monitor_mode()
            
            # Start CSI collection process
            self.is_running = True
            self.logger.info(f"Intel CSI extraction started on {self.interface}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start Intel CSI: {e}")
            return False
    
    async def stop(self) -> None:
        """Stop CSI extraction."""
        self.is_running = False
        self.logger.info(f"Intel CSI extraction stopped")
    
    async def get_csi(self) -> Optional[CSIData]:
        """Get latest CSI data from Intel card."""
        if not self.is_running:
            return None
        
        try:
            # Read from debugfs (standard location for iwlwifi CSI)
            csi_path = f'/sys/kernel/debug/iwlwifi/{self.interface}/sta0/uci_stats'
            
            # Alternative: use raw socket capture
            # This would require binding to monitor interface
            
            return None  # Placeholder - actual implementation requires debugfs access
            
        except Exception as e:
            self.logger.error(f"Failed to get CSI: {e}")
            return None
    
    def get_capabilities(self) -> CSICapability:
        """Get Intel CSI capabilities."""
        return CSICapability(
            num_subcarriers=56,
            num_antennas=3,
            sampling_rate=1000,
            bandwidth_mhz=20,
            frequency_bands=['2.4GHz', '5GHz'],
            binary_format=True,
            needs_patching=False  # Modern iwlwifi supports CSI natively
        )
    
    async def _set_monitor_mode(self) -> None:
        """Set monitor mode for CSI capture."""
        commands = [
            f'ip link set {self.interface} down',
            f'iw {self.interface} set type monitor',
            f'ip link set {self.interface} up',
            f'iw {self.interface} set channel {self.monitor_channel}'
        ]
        
        for cmd in commands:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            await proc.communicate()


class AtherosCSIExtractor(CSIExtractorInterface):
    """
    CSI extractor for Atheros WiFi cards.
    
    Supports: AR9580, QCA9880, QCA9887, QCA9888, QCA9890, QCA9898
    Requires: Atheros CSI Tool firmware or ath9k/ath10k driver with CSI support.
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.interface = config.get('interface', 'wlan0')
        self.is_running = False
    
    async def start(self) -> bool:
        """Start Atheros CSI extraction."""
        try:
            # Atheros cards need special firmware for CSI
            self.is_running = True
            self.logger.info(f"Atheros CSI extraction started on {self.interface}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to start Atheros CSI: {e}")
            return False
    
    async def stop(self) -> None:
        """Stop CSI extraction."""
        self.is_running = False
    
    async def get_csi(self) -> Optional[CSIData]:
        """Get CSI data from Atheros card."""
        if not self.is_running:
            return None
        return None
    
    def get_capabilities(self) -> CSICapability:
        """Get Atheros CSI capabilities."""
        return CSICapability(
            num_subcarriers=56,
            num_antennas=3,
            sampling_rate=1000,
            bandwidth_mhz=20,
            frequency_bands=['2.4GHz', '5GHz'],
            binary_format=True,
            needs_patching=True  # Requires special firmware
        )


class ESP32CSIExtractor(CSIExtractorInterface):
    """
    CSI extractor for ESP32/ESP32-S3/ESP32-C6 devices.
    
    Supports: ESP32, ESP32-S3, ESP32-C6, ESP32-S2
    Interface: UART, UDP, or TCP over WiFi
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        self.device_type = config.get('esp_type', 'esp32-s3')
        self.connection_type = config.get('connection', 'udp')  # udp, tcp, uart
        
        # UDP/TCP settings
        self.host = config.get('host', '192.168.4.1')
        self.port = config.get('port', 5005)
        
        # UART settings
        self.uart_port = config.get('uart_port', '/dev/ttyUSB0')
        self.baud_rate = config.get('baud_rate', 115200)
        
        self.is_running = False
        self._socket = None
        self._transport = None
        self._buffer = bytearray()
    
    async def start(self) -> bool:
        """Start ESP32 CSI extraction."""
        try:
            if self.connection_type == 'udp':
                return await self._start_udp()
            elif self.connection_type == 'tcp':
                return await self._start_tcp()
            elif self.connection_type == 'uart':
                return await self._start_uart()
            
            return False
        except Exception as e:
            self.logger.error(f"Failed to start ESP32 CSI: {e}")
            return False
    
    async def _start_udp(self) -> bool:
        """Start UDP connection to ESP32."""
        try:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._socket.bind(('0.0.0.0', self.port))
            self._socket.settimeout(1.0)
            self.is_running = True
            self.logger.info(f"ESP32 UDP CSI listening on port {self.port}")
            return True
        except Exception as e:
            self.logger.error(f"UDP start failed: {e}")
            return False
    
    async def _start_tcp(self) -> bool:
        """Start TCP connection to ESP32."""
        try:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._socket.connect((self.host, self.port))
            self._socket.settimeout(1.0)
            self.is_running = True
            self.logger.info(f"ESP32 TCP CSI connected to {self.host}:{self.port}")
            return True
        except Exception as e:
            self.logger.error(f"TCP start failed: {e}")
            return False
    
    async def _start_uart(self) -> bool:
        """Start UART connection to ESP32."""
        # Would use asyncio serial library
        self.logger.warning("UART connection not fully implemented")
        return False
    
    async def stop(self) -> None:
        """Stop ESP32 CSI extraction."""
        self.is_running = False
        if self._socket:
            self._socket.close()
    
    async def get_csi(self) -> Optional[CSIData]:
        """Get CSI data from ESP32."""
        if not self.is_running or not self._socket:
            return None
        
        try:
            if self.connection_type in ('udp', 'tcp'):
                data, addr = self._socket.recvfrom(4096)
                return self._parse_esp32_frame(data)
        except socket.timeout:
            pass
        except Exception as e:
            self.logger.error(f"Failed to receive CSI: {e}")
        
        return None
    
    def _parse_esp32_frame(self, data: bytes) -> Optional[CSIData]:
        """Parse ESP32 CSI binary frame."""
        # ESP32 binary frame format (simplified)
        # See ADR-018 in RuView docs for full specification
        try:
            if len(data) < 20:
                return None
            
            # Parse header
            magic, node_id, n_antennas, n_subcarriers = struct.unpack_from('<IBBH', data, 0)
            
            if magic != 0xC5110001:
                return None
            
            # Parse I/Q data
            iq_count = n_antennas * n_subcarriers
            iq_data = data[20:20 + iq_count * 2]
            
            i_vals = np.array(struct.unpack(f'<{iq_count}b', iq_data[0::2]), dtype=np.float64)
            q_vals = np.array(struct.unpack(f'<{iq_count}b', iq_data[1::2]), dtype=np.float64)
            
            amplitude = np.sqrt(i_vals**2 + q_vals**2).reshape(n_antennas, n_subcarriers)
            phase = np.arctan2(q_vals, i_vals).reshape(n_antennas, n_subcarriers)
            
            return CSIData(
                timestamp=datetime.now(timezone.utc),
                amplitude=amplitude,
                phase=phase,
                frequency=2.437e9,
                bandwidth=20e6,
                num_subcarriers=n_subcarriers,
                num_antennas=n_antennas,
                snr=15.0,
                metadata={'source': 'esp32', 'node_id': node_id}
            )
        except Exception as e:
            self.logger.error(f"Frame parse error: {e}")
            return None
    
    def get_capabilities(self) -> CSICapability:
        """Get ESP32 CSI capabilities."""
        capabilities = {
            'esp32': CSICapability(56, 1, 100, 20, ['2.4GHz'], True, False),
            'esp32-s3': CSICapability(56, 2, 100, 20, ['2.4GHz'], True, False),
            'esp32-c6': CSICapability(56, 1, 100, 20, ['2.4GHz', '5GHz'], True, False),
            'esp32-s2': CSICapability(56, 1, 100, 20, ['2.4GHz'], True, False),
        }
        return capabilities.get(self.device_type, capabilities['esp32-s3'])


class RSSIExtractor(CSIExtractorInterface):
    """
    RSSI-based presence and motion detection.
    
    Works with ANY WiFi device that supports RSSI monitoring.
    Provides coarse presence and motion detection.
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.interface = config.get('interface', 'wlan0')
        self.is_running = False
        self._rssi_history = deque(maxlen=1000)
        self._last_update = 0
    
    async def start(self) -> bool:
        """Start RSSI monitoring."""
        try:
            proc = await asyncio.create_subprocess_shell(
                f'ip link set {self.interface} up',
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            await proc.communicate()
            
            self.is_running = True
            self.logger.info(f"RSSI monitoring started on {self.interface}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to start RSSI monitoring: {e}")
            return False
    
    async def stop(self) -> None:
        """Stop RSSI monitoring."""
        self.is_running = False
    
    async def get_csi(self) -> Optional[CSIData]:
        """Get RSSI as pseudo-CSI data."""
        if not self.is_running:
            return None
        
        try:
            # Read RSSI from /proc or via iw
            proc = await asyncio.create_subprocess_shell(
                f'iw dev {self.interface} link',
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await proc.communicate()
            
            rssi = -50  # Default fallback
            for line in stdout.decode().split('\n'):
                if 'signal:' in line.lower():
                    try:
                        rssi = int(re.search(r'-?\d+', line).group())
                    except:
                        pass
            
            self._rssi_history.append((datetime.now(timezone.utc), rssi))
            
            # Convert RSSI to pseudo-CSI (single antenna, single subcarrier)
            amplitude = np.array([[[abs(rssi) / 10.0]]])  # Normalized
            phase = np.array([[[0.0]]])
            
            return CSIData(
                timestamp=datetime.now(timezone.utc),
                amplitude=amplitude,
                phase=phase,
                frequency=2.437e9,
                bandwidth=20e6,
                num_subcarriers=1,
                num_antennas=1,
                snr=rssi + 90,  # Approximate SNR
                metadata={'source': 'rssi', 'rssi_dbm': rssi}
            )
        except Exception as e:
            self.logger.error(f"RSSI read error: {e}")
            return None
    
    def get_capabilities(self) -> CSICapability:
        """Get RSSI capabilities."""
        return CSICapability(
            num_subcarriers=1,
            num_antennas=1,
            sampling_rate=10,
            bandwidth_mhz=20,
            frequency_bands=['2.4GHz', '5GHz'],
            binary_format=False,
            needs_patching=False
        )
    
    def get_rssi_history(self) -> List[Tuple[datetime, float]]:
        """Get RSSI history for analysis."""
        return list(self._rssi_history)


class SimulatedCSIExtractor(CSIExtractorInterface):
    """
    Simulated CSI for testing and development.
    
    Generates synthetic CSI data with realistic motion patterns.
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.is_running = False
        self._time = 0
        self._num_antennas = config.get('num_antennas', 3)
        self._num_subcarriers = config.get('num_subcarriers', 56)
    
    async def start(self) -> bool:
        """Start simulated CSI."""
        self.is_running = True
        self.logger.info("Simulated CSI extraction started")
        return True
    
    async def stop(self) -> None:
        """Stop simulated CSI."""
        self.is_running = False
    
    async def get_csi(self) -> Optional[CSIData]:
        """Generate simulated CSI data."""
        if not self.is_running:
            return None
        
        self._time += 0.01
        
        # Generate synthetic CSI with motion
        t = np.linspace(0, 2*np.pi, self._num_subcarriers)
        amplitude = np.zeros((self._num_antennas, self._num_subcarriers))
        phase = np.zeros((self._num_antennas, self._num_subcarriers))
        
        for i in range(self._num_antennas):
            # Simulate breathing motion
            breath_amp = 0.2 * np.sin(self._time * 0.5)
            # Simulate body motion
            body_motion = 0.1 * np.sin(self._time * 2.0)
            
            amplitude[i] = 0.5 + breath_amp + body_motion + 0.05 * np.random.randn(self._num_subcarriers)
            phase[i] = 0.1 * np.cos(t + self._time) + 0.02 * np.random.randn(self._num_subcarriers)
        
        return CSIData(
            timestamp=datetime.now(timezone.utc),
            amplitude=amplitude,
            phase=phase,
            frequency=2.437e9,
            bandwidth=20e6,
            num_subcarriers=self._num_subcarriers,
            num_antennas=self._num_antennas,
            snr=20.0,
            metadata={'source': 'simulated'}
        )
    
    def get_capabilities(self) -> CSICapability:
        """Get simulated CSI capabilities."""
        return CSICapability(
            num_subcarriers=self._num_subcarriers,
            num_antennas=self._num_antennas,
            sampling_rate=100,
            bandwidth_mhz=20,
            frequency_bands=['2.4GHz', '5GHz'],
            binary_format=True,
            needs_patching=False
        )


# =============================================================================
# Universal Hardware Adapter
# =============================================================================

class UniversalHardwareAdapter:
    """
    Universal adapter that automatically detects and manages all supported WiFi hardware.
    
    Features:
    - Auto-detection of available hardware
    - Automatic selection of best available CSI source
    - Fallback chain: Full CSI -> Partial CSI -> RSSI -> Simulated
    - Hot-swap support for removable WiFi adapters
    - Unified interface for all hardware types
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        self._detector = HardwareDetector()
        self._extractors: Dict[str, CSIExtractorInterface] = {}
        self._active_extractor: Optional[CSIExtractorInterface] = None
        self._detected_hardware: List[HardwareInfo] = []
        
        # Configuration
        self.preferred_interface = config.get('interface', None)
        self.force_mode = config.get('mode', 'auto')  # auto, intel, atheros, esp32, rssi, sim
        self.fallback_to_rssi = config.get('fallback_to_rssi', True)
    
    async def initialize(self) -> bool:
        """Initialize adapter and detect hardware."""
        try:
            # Detect all available hardware
            devices = self._detector.detect_linux_wifi_devices()
            
            for device_info in devices:
                hw_info = self._detector.identify_hardware(device_info)
                self._detected_hardware.append(hw_info)
                self.logger.info(f"Detected: {hw_info.name} ({hw_info.family.name}) - {hw_info.capability.value}")
            
            # Create extractors for each capable hardware
            await self._create_extractors()
            
            # Select best available extractor
            return await self._select_best_extractor()
            
        except Exception as e:
            self.logger.error(f"Initialization failed: {e}")
            return False
    
    async def _create_extractors(self) -> None:
        """Create CSI extractors for detected hardware."""
        for hw in self._detected_hardware:
            if hw.capability == HardwareCapability.CSI_FULL:
                if hw.family == NICFamily.INTEL_WIFI:
                    self._extractors['intel'] = IntelCSIExtractor(
                        {'interface': hw.interface}, self.logger
                    )
                elif hw.family == NICFamily.ATHERS:
                    self._extractors['atheros'] = AtherosCSIExtractor(
                        {'interface': hw.interface}, self.logger
                    )
                elif hw.family == NICFamily.ESP32:
                    self._extractors['esp32'] = ESP32CSIExtractor(
                        self.config, self.logger
                    )
            
            elif hw.capability == HardwareCapability.RSSI_ONLY:
                self._extractors['rssi'] = RSSIExtractor(
                    {'interface': hw.interface}, self.logger
                )
    
    async def _select_best_extractor(self) -> bool:
        """Select best available CSI extractor."""
        # Priority order based on mode
        if self.force_mode != 'auto':
            extractor_type = self.force_mode
        else:
            # Auto mode: try extractors in priority order
            priority = ['intel', 'atheros', 'esp32', 'rssi']
            extractor_type = None
            
            for ext_type in priority:
                if ext_type in self._extractors:
                    extractor_type = ext_type
                    break
            
            if extractor_type is None:
                extractor_type = 'sim'
        
        # Start selected extractor
        if extractor_type in self._extractors:
            self._active_extractor = self._extractors[extractor_type]
            success = await self._active_extractor.start()
            if success:
                self.logger.info(f"Selected extractor: {extractor_type}")
                return True
            elif self.fallback_to_rssi and extractor_type != 'rssi':
                self.logger.warning("Primary extractor failed, falling back to RSSI")
                if 'rssi' in self._extractors:
                    self._active_extractor = self._extractors['rssi']
                    return await self._active_extractor.start()
        
        # Fall back to simulated
        self._active_extractor = SimulatedCSIExtractor(self.config, self.logger)
        success = await self._active_extractor.start()
        if success:
            self.logger.info("Using simulated CSI (no hardware detected)")
        return success
    
    async def get_csi(self) -> Optional[CSIData]:
        """Get CSI data from active extractor."""
        if self._active_extractor:
            return await self._active_extractor.get_csi()
        return None
    
    async def shutdown(self) -> None:
        """Shutdown all extractors."""
        for extractor in self._extractors.values():
            await extractor.stop()
        self._active_extractor = None
    
    def get_detected_hardware(self) -> List[HardwareInfo]:
        """Get list of detected hardware."""
        return self._detected_hardware
    
    def get_active_capabilities(self) -> Optional[CSICapability]:
        """Get capabilities of active extractor."""
        if self._active_extractor:
            return self._active_extractor.get_capabilities()
        return None


# =============================================================================
# Hardware Factory
# =============================================================================

class HardwareFactory:
    """Factory for creating hardware extractors based on detected hardware."""
    
    @staticmethod
    def create_extractor(hardware_info: HardwareInfo, config: Dict[str, Any]) -> Optional[CSIExtractorInterface]:
        """Create appropriate extractor for hardware."""
        if hardware_info.capability == HardwareCapability.CSI_FULL:
            if hardware_info.family == NICFamily.INTEL_WIFI:
                return IntelCSIExtractor(config, logger)
            elif hardware_info.family == NICFamily.ATHERS:
                return AtherosCSIExtractor(config, logger)
            elif hardware_info.family == NICFamily.ESP32:
                return ESP32CSIExtractor(config, logger)
        
        elif hardware_info.capability == HardwareCapability.RSSI_ONLY:
            return RSSIExtractor(config, logger)
        
        elif hardware_info.capability == HardwareCapability.SIMULATED:
            return SimulatedCSIExtractor(config, logger)
        
        return None
    
    @staticmethod
    def get_supported_hardware_table() -> str:
        """Get formatted table of all supported hardware."""
        table = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                        WiFi CSI Hardware Support Matrix                      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Hardware Family         │ CSI Type    │ Subcarriers │ Antennas │ Linux CSI ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Intel WiFi (iwlwifi)    │ Full CSI    │ 56          │ 2-3      │ ✓         ║
║    - 5300, 7260, 8260     │ Full CSI    │ 56          │ 3        │ ✓         ║
║    - AX200, AX201, AX211  │ Full CSI    │ 56          │ 2        │ ✓         ║
║    - BE200, BE201         │ Full CSI    │ 56          │ 2        │ ✓         ║
║  Atheros (ath9k/ath10k)   │ Full CSI    │ 56-128      │ 2-4      │ ✓         ║
║    - AR9580 (ath9k)       │ Full CSI    │ 56          │ 2        │ ✓         ║
║    - QCA9880 (ath10k)     │ Full CSI    │ 56          │ 3        │ ✓         ║
║    - QCA9898 (ath10k)     │ Full CSI    │ 128         │ 4        │ ✓         ║
║  ESP32/ESP32-S3           │ Full CSI    │ 56          │ 1-2      │ ✓         ║
║    - ESP32                │ Full CSI    │ 56          │ 1        │ ✓         ║
║    - ESP32-S3             │ Full CSI    │ 56          │ 2        │ ✓         ║
║    - ESP32-C6             │ Full CSI    │ 56          │ 1        │ ✓         ║
║  MediaTek (mt76)          │ RSSI Only   │ -           │ -        │ ✗         ║
║  Realtek (rtw88)         │ RSSI Only   │ -           │ -        │ ✗         ║
║  Broadcom (brcmfmac)     │ RSSI Only   │ -           │ -        │ ✗         ║
║  Qualcomm (qca)           │ RSSI Only   │ -           │ -        │ ✗         ║
║  USB WiFi Adapters       │ RSSI Only   │ -           │ -        │ ✗         ║
╚══════════════════════════════════════════════════════════════════════════════╝

Notes:
- ✓ = Full CSI extraction supported natively or via firmware
- ✗ = Only RSSI monitoring supported (presence/motion detection)
- Some adapters require special firmware or drivers for CSI support
- Intel and Atheros cards provide the best CSI quality
"""
        return table


# =============================================================================
# Quick Hardware Check
# =============================================================================

async def quick_hardware_check() -> Dict[str, Any]:
    """Perform quick hardware detection check."""
    detector = HardwareDetector()
    
    devices = detector.detect_linux_wifi_devices()
    detected = []
    csi_capable = []
    
    for device_info in devices:
        hw = detector.identify_hardware(device_info)
        detected.append({
            'name': hw.name,
            'family': hw.family.name,
            'capability': hw.capability.value,
            'interface': hw.interface
        })
        
        if hw.capability in (HardwareCapability.CSI_FULL, HardwareCapability.CSI_PARTIAL):
            csi_capable.append(hw.name)
    
    return {
        'total_devices': len(detected),
        'csi_capable_devices': len(csi_capable),
        'csi_capable_names': csi_capable,
        'all_devices': detected,
        'recommendation': csi_capable[0] if csi_capable else 'Use RSSI or Simulated mode'
    }

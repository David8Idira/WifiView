"""Hardware abstraction layer for WiFi-DensePose system."""

from .csi_extractor import CSIData, CSIExtractor, CSIParseError, CSIExtractionError
from .universal_adapter import (
    # Hardware detection
    HardwareDetector,
    HardwareInfo,
    HardwareCapability,
    NICFamily,
    CSICapability,
    # Extractors
    IntelCSIExtractor,
    AtherosCSIExtractor,
    ESP32CSIExtractor,
    RSSIExtractor,
    SimulatedCSIExtractor,
    CSIExtractorInterface,
    # Adapter
    UniversalHardwareAdapter,
    HardwareFactory,
    # Utilities
    quick_hardware_check,
)

__all__ = [
    # CSI Extractor
    'CSIData',
    'CSIExtractor',
    'CSIParseError', 
    'CSIExtractionError',
    # Universal Adapter
    'HardwareDetector',
    'HardwareInfo',
    'HardwareCapability',
    'NICFamily',
    'CSICapability',
    'IntelCSIExtractor',
    'AtherosCSIExtractor',
    'ESP32CSIExtractor',
    'RSSIExtractor',
    'SimulatedCSIExtractor',
    'CSIExtractorInterface',
    'UniversalHardwareAdapter',
    'HardwareFactory',
    'quick_hardware_check',
]

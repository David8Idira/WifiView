"""
Commodity WiFi Sensing Module (ADR-013)
=======================================

RSSI-based presence and motion detection using standard Linux WiFi metrics.
This module provides real signal processing from commodity WiFi hardware,
extracting presence and motion features from RSSI time series.

Components:
    - rssi_collector: Data collection from Linux WiFi interfaces
    - feature_extractor: Time-domain and frequency-domain feature extraction
    - classifier: Presence and motion classification from features
    - backend: Common sensing backend interface
    - person_classifier: Person characteristic classification (age, gender)

Capabilities:
    - PRESENCE: Detect whether a person is present in the sensing area
    - MOTION: Classify motion level (absent / still / active)
    - PERSON: Classify person characteristics (age group, gender, activity)

Note: This module uses RSSI only. For higher-fidelity sensing (respiration,
pose estimation), CSI-capable hardware and the full DensePose pipeline
are required.
"""

from v1.src.sensing.rssi_collector import (
    LinuxWifiCollector,
    SimulatedCollector,
    WindowsWifiCollector,
    WifiSample,
)
from v1.src.sensing.feature_extractor import (
    RssiFeatureExtractor,
    RssiFeatures,
)
from v1.src.sensing.classifier import (
    PresenceClassifier,
    SensingResult,
    MotionLevel,
)
from v1.src.sensing.backend import (
    SensingBackend,
    CommodityBackend,
    Capability,
)
from v1.src.sensing.person_classifier import (
    PersonClassifier,
    PersonClassificationResult,
    PersonProfile,
    SimulatedHumanGenerator,
    AgeGroup,
    Gender,
    PhysicalBuild,
    ActivityLevel,
)

__all__ = [
    # RSSI Collectors
    "LinuxWifiCollector",
    "SimulatedCollector",
    "WindowsWifiCollector",
    "WifiSample",
    # Feature Extraction
    "RssiFeatureExtractor",
    "RssiFeatures",
    # Presence Classification
    "PresenceClassifier",
    "SensingResult",
    "MotionLevel",
    # Backend
    "SensingBackend",
    "CommodityBackend",
    "Capability",
    # Person Classification
    "PersonClassifier",
    "PersonClassificationResult",
    "PersonProfile",
    "SimulatedHumanGenerator",
    "AgeGroup",
    "Gender",
    "PhysicalBuild",
    "ActivityLevel",
]

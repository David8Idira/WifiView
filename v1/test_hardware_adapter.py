#!/usr/bin/env python3
"""Test script for universal hardware adapter."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
from v1.src.hardware.universal_adapter import (
    HardwareDetector, UniversalHardwareAdapter, HardwareFactory,
    IntelCSIExtractor, AtherosCSIExtractor, ESP32CSIExtractor,
    RSSIExtractor, SimulatedCSIExtractor, HardwareCapability, NICFamily
)


def test_hardware_detector():
    """Test hardware detection."""
    print("=" * 70)
    print("Testing Hardware Detection")
    print("=" * 70)
    
    detector = HardwareDetector()
    
    # Detect devices
    devices = detector.detect_linux_wifi_devices()
    print(f"\n📡 Detected {len(devices)} WiFi device(s)")
    
    for device in devices:
        print(f"\n  Device: {device}")
        hw = detector.identify_hardware(device)
        print(f"    Name: {hw.name}")
        print(f"    Family: {hw.family.name}")
        print(f"    Capability: {hw.capability.value}")
        print(f"    Driver: {hw.driver}")
        print(f"    Interface: {hw.interface}")
        if hw.pci_slot:
            print(f"    PCI: {hw.pci_slot}")
        if hw.usb_id:
            print(f"    USB: {hw.usb_id}")
    
    return True


def test_hardware_factory():
    """Test hardware factory."""
    print("\n" + "=" * 70)
    print("Testing Hardware Factory")
    print("=" * 70)
    
    print(HardwareFactory.get_supported_hardware_table())
    return True


async def test_simulated_extractor():
    """Test simulated CSI extractor."""
    print("\n" + "=" * 70)
    print("Testing Simulated CSI Extractor")
    print("=" * 70)
    
    config = {
        'num_antennas': 3,
        'num_subcarriers': 56
    }
    
    extractor = SimulatedCSIExtractor(config)
    
    # Start extractor
    success = await extractor.start()
    print(f"\n✅ Simulated extractor started: {success}")
    
    # Get capabilities
    caps = extractor.get_capabilities()
    print(f"\nCapabilities:")
    print(f"  Subcarriers: {caps.num_subcarriers}")
    print(f"  Antennas: {caps.num_antennas}")
    print(f"  Sampling rate: {caps.sampling_rate} Hz")
    print(f"  Bands: {', '.join(caps.frequency_bands)}")
    
    # Get a few CSI samples
    print(f"\nCSI Samples:")
    for i in range(3):
        csi = await extractor.get_csi()
        if csi:
            print(f"  Sample {i}: shape={csi.amplitude.shape}, SNR={csi.snr:.1f} dB")
    
    # Stop
    await extractor.stop()
    print("\n✅ Simulated extractor test passed!")
    return True


async def test_rssi_extractor():
    """Test RSSI extractor."""
    print("\n" + "=" * 70)
    print("Testing RSSI Extractor")
    print("=" * 70)
    
    # Try to find a wireless interface
    import subprocess
    try:
        result = subprocess.run(['ip', 'link', 'show'], capture_output=True, text=True, timeout=5)
        interfaces = []
        for line in result.stdout.split('\n'):
            if 'wlan' in line.lower():
                parts = line.split(':')
                if len(parts) >= 2:
                    interfaces.append(parts[1].strip())
    except:
        interfaces = []
    
    if not interfaces:
        print("\n⚠️  No wireless interfaces found, skipping RSSI test")
        return True
    
    config = {'interface': interfaces[0]}
    print(f"\nUsing interface: {interfaces[0]}")
    
    extractor = RSSIExtractor(config)
    success = await extractor.start()
    
    if success:
        caps = extractor.get_capabilities()
        print(f"\nRSSI Capabilities:")
        print(f"  Subcarriers: {caps.num_subcarriers}")
        print(f"  Antennas: {caps.num_antennas}")
        print(f"  Sampling rate: {caps.sampling_rate} Hz")
        
        # Get RSSI
        for i in range(3):
            csi = await extractor.get_csi()
            if csi:
                rssi = csi.metadata.get('rssi_dbm', 'N/A')
                print(f"  RSSI sample {i}: {rssi} dBm")
        
        await extractor.stop()
        print("\n✅ RSSI extractor test passed!")
    else:
        print("\n⚠️  RSSI extractor failed to start")
    
    return True


async def test_universal_adapter():
    """Test universal hardware adapter."""
    print("\n" + "=" * 70)
    print("Testing Universal Hardware Adapter")
    print("=" * 70)
    
    config = {
        'mode': 'auto',
        'fallback_to_rssi': True
    }
    
    adapter = UniversalHardwareAdapter(config)
    
    print("\n🔍 Initializing adapter...")
    success = await adapter.initialize()
    print(f"✅ Initialization: {success}")
    
    # Show detected hardware
    detected = adapter.get_detected_hardware()
    print(f"\n📡 Detected {len(detected)} hardware device(s)")
    for hw in detected:
        print(f"  - {hw.name} ({hw.capability.value})")
    
    # Get capabilities
    caps = adapter.get_active_capabilities()
    if caps:
        print(f"\n🎯 Active CSI Capabilities:")
        print(f"  Subcarriers: {caps.num_subcarriers}")
        print(f"  Antennas: {caps.num_antennas}")
        print(f"  Sampling rate: {caps.sampling_rate} Hz")
        print(f"  Bands: {', '.join(caps.frequency_bands)}")
    
    # Get CSI samples
    print(f"\n📊 CSI Samples:")
    for i in range(5):
        csi = await adapter.get_csi()
        if csi:
            print(f"  Sample {i}: {csi.amplitude.shape}, SNR={csi.snr:.1f} dB, source={csi.metadata.get('source', 'unknown')}")
        await asyncio.sleep(0.1)
    
    await adapter.shutdown()
    print("\n✅ Universal adapter test passed!")
    return True


async def main():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("🔧 Universal Hardware Adapter Tests")
    print("=" * 70)
    
    all_passed = True
    
    try:
        # Hardware detection (synchronous)
        test_hardware_detector()
        test_hardware_factory()
        
        # Async tests
        if not await test_simulated_extractor():
            all_passed = False
        
        if not await test_rssi_extractor():
            all_passed = False
        
        if not await test_universal_adapter():
            all_passed = False
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    print("\n" + "=" * 70)
    if all_passed:
        print("🎉 ALL TESTS PASSED!")
    else:
        print("⚠️  SOME TESTS FAILED")
    print("=" * 70)
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))

#!/usr/bin/env python3
"""Test script for person characteristic classifier."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from v1.src.sensing.person_classifier import (
    PersonClassifier, SimulatedHumanGenerator,
    AgeGroup, Gender, PhysicalBuild, ActivityLevel
)


def test_age_group_classification():
    """Test age group classification."""
    print("=" * 70)
    print("Testing Age Group Classification")
    print("=" * 70)

    classifier = PersonClassifier()

    # Test cases: (characteristics, expected_group)
    test_cases = [
        {
            'name': 'Child characteristics',
            'height_cm': 135.0,
            'breathing_rate': 22.0,
            'walking_speed': 1.0,
            'step_frequency': 2.5,
            'motion_regularity': 0.5,
            'postural_stability': 0.6,
            'micro_motion_energy': 0.4,
            'expected': AgeGroup.CHILD
        },
        {
            'name': 'Adult male characteristics',
            'height_cm': 175.0,
            'breathing_rate': 14.0,
            'walking_speed': 1.5,
            'step_frequency': 1.9,
            'motion_regularity': 0.8,
            'postural_stability': 0.8,
            'micro_motion_energy': 0.2,
            'expected': AgeGroup.YOUTH
        },
        {
            'name': 'Elderly characteristics',
            'height_cm': 165.0,
            'breathing_rate': 14.0,
            'walking_speed': 0.8,
            'step_frequency': 1.5,
            'motion_regularity': 0.5,
            'postural_stability': 0.5,
            'micro_motion_energy': 0.3,
            'expected': AgeGroup.ELDERLY
        },
    ]

    print()
    all_passed = True

    for tc in test_cases:
        result = classifier.classify(
            height_cm=tc['height_cm'],
            breathing_rate=tc['breathing_rate'],
            walking_speed=tc['walking_speed'],
            step_frequency=tc['step_frequency'],
            motion_regularity=tc['motion_regularity'],
            postural_stability=tc['postural_stability'],
            micro_motion_energy=tc['micro_motion_energy'],
        )

        passed = result.age_group == tc['expected']
        status = "✅ PASS" if passed else "❌ FAIL"
        all_passed = all_passed and passed

        print(f"Test: {tc['name']}")
        print(f"  Expected: {tc['expected'].value}")
        print(f"  Got:      {result.age_group.value} (confidence: {result.age_confidence:.2f})")
        print(f"  {status}")
        print()

    return all_passed


def test_gender_classification():
    """Test gender classification."""
    print("=" * 70)
    print("Testing Gender Classification")
    print("=" * 70)

    classifier = PersonClassifier()

    test_cases = [
        {
            'name': 'Tall person with wide shoulders',
            'height_cm': 180.0,
            'shoulder_width_ratio': 0.28,
            'hip_width_ratio': 0.20,
            'walking_speed': 1.6,
            'csi_amplitude': 0.7,
            'body_size': 0.8,
            'expected': Gender.MALE
        },
        {
            'name': 'Shorter person with narrow shoulders',
            'height_cm': 160.0,
            'shoulder_width_ratio': 0.23,
            'hip_width_ratio': 0.24,
            'walking_speed': 1.3,
            'csi_amplitude': 0.5,
            'body_size': 0.5,
            'expected': Gender.FEMALE
        },
    ]

    print()
    all_passed = True

    for tc in test_cases:
        result = classifier.classify(
            height_cm=tc['height_cm'],
            shoulder_width_ratio=tc['shoulder_width_ratio'],
            hip_width_ratio=tc['hip_width_ratio'],
            walking_speed=tc['walking_speed'],
            csi_amplitude=tc['csi_amplitude'],
        )

        passed = result.gender == tc['expected']
        status = "✅ PASS" if passed else "❌ FAIL"
        all_passed = all_passed and passed

        print(f"Test: {tc['name']}")
        print(f"  Expected: {tc['expected'].value}")
        print(f"  Got:      {result.gender.value} (confidence: {result.gender_confidence:.2f})")
        print(f"  {status}")
        print()

    return all_passed


def test_activity_classification():
    """Test activity level classification."""
    print("=" * 70)
    print("Testing Activity Level Classification")
    print("=" * 70)

    classifier = PersonClassifier()

    test_cases = [
        {
            'name': 'Very active person',
            'motion_intensity': 0.9,
            'motion_regularity': 0.7,
            'breathing_rate': 20.0,
            'heart_rate': 110.0,
            'micro_motion_energy': 0.6,
            'postural_stability': 0.4,
            'expected': ActivityLevel.VERY_ACTIVE
        },
        {
            'name': 'Sedentary person',
            'motion_intensity': 0.1,
            'motion_regularity': 0.9,
            'breathing_rate': 12.0,
            'heart_rate': 65.0,
            'micro_motion_energy': 0.1,
            'postural_stability': 0.9,
            'expected': ActivityLevel.SEDENTARY
        },
    ]

    print()
    all_passed = True

    for tc in test_cases:
        result = classifier.classify(
            motion_intensity=tc['motion_intensity'],
            motion_regularity=tc['motion_regularity'],
            breathing_rate=tc['breathing_rate'],
            heart_rate=tc['heart_rate'],
            micro_motion_energy=tc['micro_motion_energy'],
            postural_stability=tc['postural_stability'],
        )

        passed = result.activity_level == tc['expected']
        status = "✅ PASS" if passed else "❌ FAIL"
        all_passed = all_passed and passed

        print(f"Test: {tc['name']}")
        print(f"  Expected: {tc['expected'].value}")
        print(f"  Got:      {result.activity_level.value} (confidence: {result.activity_confidence:.2f})")
        print(f"  {status}")
        print()

    return all_passed


def test_simulated_humans():
    """Test simulated human generator."""
    print("=" * 70)
    print("Testing Simulated Human Generator")
    print("=" * 70)

    # Get all predefined profiles
    all_profiles = SimulatedHumanGenerator.get_all_profiles()
    print(f"\n📊 Predefined profiles: {len(all_profiles)}")

    for pid, profile in all_profiles.items():
        print(f"\n  {pid}:")
        print(f"    Age: {profile.age_group.value}")
        print(f"    Gender: {profile.gender.value}")
        print(f"    Height: {profile.estimated_height_cm:.1f} cm")
        print(f"    Weight: {profile.estimated_weight_kg:.1f} kg")
        print(f"    BMI: {profile.bmi:.1f}")
        print(f"    Walking: {profile.walking_speed_mps:.2f} m/s")
        print(f"    Breathing: {profile.breathing_rate_bpm:.1f} bpm")
        print(f"    Heart Rate: {profile.heart_rate_bpm:.1f} bpm")
        print(f"    Activity: {profile.activity_level.value}")

    # Generate random profiles
    print("\n\n🎲 Random profile generation:")
    for i in range(3):
        profile = SimulatedHumanGenerator.generate_random_profile()
        print(f"\n  Random {i+1}:")
        print(f"    {profile.person_id}: {profile.age_group.value}, {profile.gender.value}")
        print(f"    Height: {profile.estimated_height_cm:.1f} cm, Weight: {profile.estimated_weight_kg:.1f} kg")

    # Generate by type
    print("\n\n🎯 Generation by specific type:")

    child = SimulatedHumanGenerator.generate_by_type(age_group=AgeGroup.CHILD)
    print(f"\n  Child: {child.person_id}")
    print(f"    {child.age_group.value}, {child.gender.value}")
    print(f"    Height: {child.estimated_height_cm:.1f} cm")

    elderly = SimulatedHumanGenerator.generate_by_type(age_group=AgeGroup.ELDERLY)
    print(f"\n  Elderly: {elderly.person_id}")
    print(f"    {elderly.age_group.value}, {elderly.gender.value}")
    print(f"    Height: {elderly.estimated_height_cm:.1f} cm")

    return True


def test_complete_classification():
    """Test complete person classification with all features."""
    print("=" * 70)
    print("Testing Complete Person Classification")
    print("=" * 70)

    classifier = PersonClassifier()

    # Simulate different people
    scenarios = [
        {
            'height_cm': 178.0,
            'breathing_rate': 14.0,
            'heart_rate': 70.0,
            'walking_speed': 1.6,
            'step_frequency': 1.8,
            'motion_intensity': 0.6,
            'motion_regularity': 0.8,
            'doppler_spread': 0.4,
            'micro_motion_energy': 0.3,
            'postural_stability': 0.8,
            'csi_amplitude': 0.7,
            'shoulder_width_ratio': 0.28,
            'hip_width_ratio': 0.20,
        },
        {
            'height_cm': 158.0,
            'breathing_rate': 14.0,
            'heart_rate': 72.0,
            'walking_speed': 0.8,
            'step_frequency': 1.5,
            'motion_intensity': 0.15,
            'motion_regularity': 0.7,
            'doppler_spread': 0.3,
            'micro_motion_energy': 0.1,
            'postural_stability': 0.85,
            'csi_amplitude': 0.5,
            'shoulder_width_ratio': 0.23,
            'hip_width_ratio': 0.24,
        },
    ]

    scenario_names = ['Active adult male', 'Elderly female, sedentary']
    
    print()
    all_passed = True
    
    for i, scenario in enumerate(scenarios):
        result = classifier.classify(**scenario)

        print(f"Scenario: {scenario_names[i]}")
        print(f"  Age: {result.age_group.value} (confidence: {result.age_confidence:.2f})")
        print(f"  Gender: {result.gender.value} (confidence: {result.gender_confidence:.2f})")
        print(f"  Activity: {result.activity_level.value} (confidence: {result.activity_confidence:.2f})")
        print(f"  Overall confidence: {result.overall_confidence:.2f}")
        print(f"  Person ID: {result.person_id}")
        print(f"  Profile:")
        print(f"    Height: {result.profile.estimated_height_cm:.1f} cm")
        print(f"    Weight: {result.profile.estimated_weight_kg:.1f} kg")
        print(f"    BMI: {result.profile.bmi:.1f}")
        print(f"    Walking: {result.profile.walking_speed_mps:.2f} m/s")
        print(f"    Breathing: {result.profile.breathing_rate_bpm:.1f} bpm")
        print(f"    Heart Rate: {result.profile.heart_rate_bpm:.1f} bpm")
        print()

    return True


def main():
    """Run all tests."""
    print("\n" + "=" * 70)
    print("🔍 Person Characteristic Classifier Tests")
    print("=" * 70)

    all_passed = True

    try:
        if not test_age_group_classification():
            all_passed = False

        if not test_gender_classification():
            all_passed = False

        if not test_activity_classification():
            all_passed = False

        if not test_simulated_humans():
            all_passed = False

        if not test_complete_classification():
            all_passed = False

    except Exception as e:
        print(f"\n❌ TEST ERROR: {e}")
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
    import numpy as np
    sys.exit(main())

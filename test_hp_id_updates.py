"""Test script to verify heatpump_id parameter works correctly in all endpoints."""
import requests
import json

BASE_URL = "http://localhost:8000"

def test_power_forecast_with_hp_ids():
    """Test power forecast endpoint with different heat pump IDs."""
    print("=" * 80)
    print("TEST 1: Power Forecast with Different Heat Pump IDs")
    print("=" * 80)
    
    # Test all 4 heat pumps
    for hp_id in [1, 2, 3, 4]:
        print(f"\n--- Testing Heat Pump ID {hp_id} ---")
        
        payload = {
            "target_date": "2027-01-15",
            "heatpump_id": hp_id,
            "tin_initial": 21.5
        }
        
        response = requests.post(f"{BASE_URL}/forecasts/power", json=payload, timeout=60)
        
        if response.status_code == 200:
            data = response.json()
            metadata = data.get("metadata", {})
            
            print(f"✅ Success!")
            print(f"   HP ID: {metadata.get('heatpump_id')}")
            print(f"   Building ID: {metadata.get('building_id')}")
            print(f"   Model Type: {metadata.get('model_type')}")
            print(f"   Location: {metadata.get('location')}")
            print(f"   Lat/Long: {metadata.get('latitude')}, {metadata.get('longitude')}")
            print(f"   Mean Power: {metadata.get('mean_power_kw')} kW")
            print(f"   Total Energy: {metadata.get('total_energy_kwh')} kWh")
            print(f"   Model Source: {metadata.get('model_source')}")
        else:
            print(f"❌ Failed: {response.status_code}")
            print(f"   Error: {response.text}")

def test_optimize_with_hp_ids():
    """Test optimization endpoint with different heat pump IDs."""
    print("\n" + "=" * 80)
    print("TEST 2: Optimization with Different Heat Pump IDs (Winter Date)")
    print("=" * 80)
    
    # Test HP IDs 1 and 3 (one from each model type)
    for hp_id in [1, 3]:
        print(f"\n--- Testing Heat Pump ID {hp_id} ---")
        
        payload = {
            "target_date": "2027-01-15",
            "heatpump_id": hp_id,
            "tin_initial": 21.5
        }
        
        response = requests.post(f"{BASE_URL}/optimize", json=payload, timeout=60)
        
        if response.status_code == 200:
            data = response.json()
            metadata = data.get("metadata", {})
            kpis = data.get("kpis", {})
            
            print(f"✅ Success!")
            print(f"   HP ID: {metadata.get('heatpump_id')}")
            print(f"   Building ID: {metadata.get('building_id')}")
            print(f"   Model Type: {metadata.get('model_type')}")
            print(f"   Location: {metadata.get('location')}")
            print(f"   Optimization Mode: {kpis.get('optimization_mode')}")
            print(f"   Cost Saving: €{kpis.get('cost_saving_eur')} ({kpis.get('cost_saving_pct')}%)")
            print(f"   Comfort Violations: {kpis.get('comfort_violations')}")
        else:
            print(f"❌ Failed: {response.status_code}")
            print(f"   Error: {response.text}")

def test_default_hp_id():
    """Test that default HP ID (3) works when not specified."""
    print("\n" + "=" * 80)
    print("TEST 3: Default Heat Pump ID (should be 3)")
    print("=" * 80)
    
    # Test power forecast without specifying HP ID
    payload = {
        "target_date": "2027-01-15"
    }
    
    response = requests.post(f"{BASE_URL}/forecasts/power", json=payload, timeout=60)
    
    if response.status_code == 200:
        data = response.json()
        metadata = data.get("metadata", {})
        
        print(f"✅ Power Forecast Default:")
        print(f"   HP ID: {metadata.get('heatpump_id')} (should be 3)")
        print(f"   Building ID: {metadata.get('building_id')} (should be 6)")
    else:
        print(f"❌ Failed: {response.status_code}")

def test_invalid_hp_id():
    """Test that invalid HP ID returns proper error."""
    print("\n" + "=" * 80)
    print("TEST 4: Invalid Heat Pump ID (should fail)")
    print("=" * 80)
    
    payload = {
        "target_date": "2027-01-15",
        "heatpump_id": 99
    }
    
    response = requests.post(f"{BASE_URL}/forecasts/power", json=payload, timeout=60)
    
    if response.status_code == 400:
        print(f"✅ Correctly rejected invalid HP ID:")
        print(f"   Status: {response.status_code}")
        print(f"   Error: {response.json().get('detail')}")
    else:
        print(f"❌ Should have failed with 400, got: {response.status_code}")

def main():
    """Run all tests."""
    try:
        test_power_forecast_with_hp_ids()
        test_optimize_with_hp_ids()
        test_default_hp_id()
        test_invalid_hp_id()
        
        print("\n" + "=" * 80)
        print("ALL TESTS COMPLETED")
        print("=" * 80)
    except requests.exceptions.ConnectionError:
        print("❌ ERROR: Could not connect to API. Is the container running?")
    except Exception as e:
        print(f"❌ ERROR: {e}")

if __name__ == "__main__":
    main()

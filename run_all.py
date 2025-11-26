#!/usr/bin/env python3
"""
run_all.py - Execute the complete ML pipeline
Runs all scripts in the correct order
"""

import sys
import os
import subprocess
from datetime import datetime

def print_header(message):
    """Print a formatted header"""
    print("\n" + "=" * 70)
    print(f"  {message}")
    print("=" * 70 + "\n")

def run_script(script_name, description):
    """Run a Python script and handle errors"""
    print_header(f"STEP: {description}")
    print(f"🚀 Running: {script_name}\n")
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False,
            text=True
        )
        print(f"\n✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ ERROR in {description}")
        print(f"Script {script_name} failed with exit code {e.returncode}")
        return False
    except FileNotFoundError:
        print(f"\n❌ ERROR: Script {script_name} not found!")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected error in {description}: {str(e)}")
        return False

def main():
    """Execute the complete pipeline"""
    start_time = datetime.now()
    
    print("\n" + "🤖" * 35)
    print("  TREND FOLLOWING ML - FULL PIPELINE EXECUTION")
    print("🤖" * 35)
    print(f"\nStarted at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Define pipeline steps in order
    pipeline = [
        ("src/fetch_data.py", "1. Fetch Stock Data"),
        ("src/compute_indicators.py", "2. Compute Technical Indicators"),
        ("src/prepare_dataset.py", "3. Prepare Dataset"),
        ("src/eda.py", "4. Exploratory Data Analysis"),
        ("src/train_model.py", "5. Train Models"),
        ("src/evaluate_model.py", "6. Evaluate Models"),
    ]
    
    # Track results
    results = []
    
    # Execute each step
    for i, (script, description) in enumerate(pipeline, 1):
        success = run_script(script, description)
        results.append((description, success))
        
        if not success:
            print_header("⚠️  PIPELINE STOPPED DUE TO ERROR")
            print(f"Failed at step {i}: {description}")
            print("\nPlease fix the error and run again.")
            break
    
    # Final summary
    end_time = datetime.now()
    duration = end_time - start_time
    
    print_header("📊 PIPELINE EXECUTION SUMMARY")
    
    for step, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} - {step}")
    
    print(f"\n⏱️  Total execution time: {duration}")
    print(f"Completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Overall status
    all_passed = all(success for _, success in results)
    if all_passed:
        print("\n" + "=" * 35)
        print("  ALL STEPS COMPLETED SUCCESSFULLY!")
        print("=" * 35 + "\n")
    else:
        print("\n" + "# " * 35)
        print("  PIPELINE COMPLETED WITH ERRORS")
        print("# " * 35 + "\n")
        sys.exit(1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user (Ctrl+C)")
        sys.exit(1)
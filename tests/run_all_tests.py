"""
Run All Tests - City-Based Architecture
Runs all test stages in sequence to verify the batch processing pipeline.
"""
import os
import sys
import subprocess
from pathlib import Path

def run_test(test_name: str, test_file: str) -> bool:
    """Run a single test and return success status."""
    print(f"\n{'=' * 70}")
    print(f"Running: {test_name}")
    print('=' * 70)
    
    test_path = Path(__file__).parent / test_file
    
    try:
        result = subprocess.run(
            [sys.executable, str(test_path)],
            capture_output=False,  # Show output in real-time
            cwd=str(Path(__file__).parent.parent)  # Run from project root
        )
        return result.returncode == 0
    except Exception as e:
        print(f"Error running test: {e}")
        return False

def main():
    print("\n" + "=" * 70)
    print(" BATCH PROCESSING CV - CITY-BASED ARCHITECTURE TESTS")
    print("=" * 70)
    
    print("\n📋 Test Sequence:")
    print("   1. S3 Connection - Verify bucket access")
    print("   2. Video Processing - Load models, process video")
    print("   3. Full Pipeline - End-to-end with city detection")
    print("   4. DynamoDB - City-based table operations")
    print("   5. Complete Pipeline (optional) - Full integration test")
    
    results = {}
    
    # Stage 1: S3 Connection
    results['S3 Connection'] = run_test(
        "Stage 1: S3 Connection",
        "test_s3_connection.py"
    )
    
    if not results['S3 Connection']:
        print("\n❌ S3 test failed. Fix before continuing.")
        print("   Check: AWS credentials, bucket name, region")
        return 1
    
    # Stage 2: Video Processing
    results['Video Processing'] = run_test(
        "Stage 2: Video Processing",
        "test_video_processing.py"
    )
    
    if not results['Video Processing']:
        print("\n❌ Video processing test failed.")
        print("   Check: YOLO model paths, video codec support")
        return 1
    
    # Stage 3: Full Pipeline (City-Based)
    results['Full Pipeline'] = run_test(
        "Stage 3: Full Pipeline (City-Based)",
        "test_full_pipeline.py"
    )
    
    if not results['Full Pipeline']:
        print("\n❌ Full pipeline test failed.")
        print("   Check: Geocoding API, H3 library")
        return 1
    
    # Stage 4: DynamoDB (City-Based)
    results['DynamoDB'] = run_test(
        "Stage 4: DynamoDB (City-Based)",
        "test_dynamodb.py"
    )
    
    if not results['DynamoDB']:
        print("\n❌ DynamoDB test failed.")
        print("   Check: DynamoDB permissions, table creation rights")
        return 1
    
    # Summary
    print("\n" + "=" * 70)
    print(" TEST RESULTS SUMMARY")
    print("=" * 70)
    
    all_passed = True
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"   {test_name}: {status}")
        if not passed:
            all_passed = False
    
    print()
    
    if all_passed:
        print("🎉 ALL TESTS PASSED!")
        print("\n📋 Your pipeline is ready with city-based architecture:")
        print("   • Tables: road_{city}_damage, road_{city}_congestion")
        print("   • H3 Resolution: 12 for congestion (~10m), 10 for damage (~50m)")
        print("   • Vehicle classes: all 9 (car, motorcycle, bicycle, etc.)")
        print("\n🚀 Ready to process production data!")
        print("   Run: python src/main.py")
        return 0
    else:
        print("⚠️  Some tests failed. Please fix issues before running production.")
        return 1

if __name__ == "__main__":
    sys.exit(main())

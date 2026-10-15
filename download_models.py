"""
Download YOLO model weights from S3 bucket.
Run this before starting the pipeline to ensure models are available locally.
"""

import os
import sys
from pathlib import Path
import boto3
from botocore.exceptions import ClientError

def download_models_from_s3():
    """Download model weights from S3 weights folder."""
    
    # Load environment variables
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    
    # Get configuration
    bucket_name = os.environ.get('S3_BUCKET_NAME')
    region = os.environ.get('AWS_REGION', 'eu-north-1')
    vehicle_model_path = os.environ.get('VEHICLE_MODEL_PATH', 'weights/best_Congestion.pt')
    damage_model_path = os.environ.get('DAMAGE_MODEL_PATH', 'weights/best_Pothole.pt')
    
    if not bucket_name:
        print("❌ Error: S3_BUCKET_NAME environment variable not set")
        sys.exit(1)
    
    print(f"📦 Downloading models from S3 bucket: {bucket_name}")
    print(f"🌍 Region: {region}")
    
    # Create S3 client
    try:
        s3 = boto3.client('s3', region_name=region)
    except Exception as e:
        print(f"❌ Failed to create S3 client: {e}")
        sys.exit(1)
    
    # S3 keys (in the weights folder)
    # Same file name as configured locally (e.g. weights/rfdetr_best.pth for the RF-DETR damage model)
    s3_keys = {
        'vehicle': f"weights/{Path(vehicle_model_path).name}",
        'damage': f"weights/{Path(damage_model_path).name}"
    }
    
    # Local paths
    local_paths = {
        'vehicle': Path(vehicle_model_path),
        'damage': Path(damage_model_path)
    }
    
    # Download each model
    success = True
    for model_type, s3_key in s3_keys.items():
        local_path = local_paths[model_type]
        
        # Create parent directory if needed
        local_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Check if file already exists
        if local_path.exists():
            size_mb = local_path.stat().st_size / (1024 * 1024)
            print(f"✓ {model_type.capitalize()} model already exists: {local_path} ({size_mb:.1f} MB)")
            continue
        
        print(f"⬇️  Downloading {model_type} model from s3://{bucket_name}/{s3_key}")
        
        try:
            # Download file
            s3.download_file(bucket_name, s3_key, str(local_path))
            
            # Verify download
            if local_path.exists():
                size_mb = local_path.stat().st_size / (1024 * 1024)
                print(f"✓ Successfully downloaded: {local_path} ({size_mb:.1f} MB)")
            else:
                print(f"❌ Download failed: File not found after download")
                success = False
                
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == '404':
                print(f"❌ Model not found in S3: s3://{bucket_name}/{s3_key}")
                print(f"   Please upload model to S3 first:")
                print(f"   aws s3 cp <local-model-path> s3://{bucket_name}/{s3_key}")
            else:
                print(f"❌ S3 error: {e}")
            success = False
            
        except Exception as e:
            print(f"❌ Failed to download {model_type} model: {e}")
            success = False
    
    if success:
        print("\n✅ All models downloaded successfully!")
        print("\nModel paths:")
        print(f"  Vehicle detection: {local_paths['vehicle']}")
        print(f"  Damage detection:  {local_paths['damage']}")
        return 0
    else:
        print("\n❌ Some models failed to download. Check errors above.")
        return 1


if __name__ == '__main__':
    sys.exit(download_models_from_s3())

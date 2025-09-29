#!/bin/bash

# Github URL where saved models are stored for this tutorial
BASE_URL="https://raw.githubusercontent.com/phlippe/saved_models/main/tutorial5/"

# Checkpoint path - using saved_models directory
CHECKPOINT_PATH="saved_models"

# Files to download
PRETRAINED_FILES=(
    "GoogleNet.ckpt"
    "ResNet.ckpt" 
    "ResNetPreAct.ckpt"
    "DenseNet.ckpt"
    "tensorboards/GoogleNet/events.out.tfevents.googlenet"
    "tensorboards/ResNet/events.out.tfevents.resnet"
    "tensorboards/ResNetPreAct/events.out.tfevents.resnetpreact"
    "tensorboards/DenseNet/events.out.tfevents.densenet"
)

# Create checkpoint path if it doesn't exist yet
mkdir -p "$CHECKPOINT_PATH"

# For each file, check whether it already exists. If not, try downloading it.
for file_name in "${PRETRAINED_FILES[@]}"; do
    file_path="$CHECKPOINT_PATH/$file_name"
    
    # Create directory if file contains subdirectories
    if [[ "$file_name" == *"/"* ]]; then
        dir_path=$(dirname "$file_path")
        mkdir -p "$dir_path"
    fi
    
    # Check if file already exists
    if [[ ! -f "$file_path" ]]; then
        file_url="$BASE_URL$file_name"
        echo "Downloading $file_url..."
        
        # Try downloading with wget or curl
        if command -v wget >/dev/null 2>&1; then
            if ! wget -q "$file_url" -O "$file_path"; then
                echo "Error: Failed to download $file_url"
                echo "Please try to download the file manually from the GDrive folder, or contact the author."
                exit 1
            fi
        elif command -v curl >/dev/null 2>&1; then
            if ! curl -s "$file_url" -o "$file_path"; then
                echo "Error: Failed to download $file_url"
                echo "Please try to download the file manually from the GDrive folder, or contact the author."
                exit 1
            fi
        else
            echo "Error: Neither wget nor curl is available. Please install one of them to download files."
            exit 1
        fi
        
        echo "Successfully downloaded $file_name"
    else
        echo "File $file_name already exists, skipping download."
    fi
done

echo "Download process completed!"
#!/bin/bash

# Script to download images from a remote server based on a list of absolute paths
# Usage: ./download_images.sh <file_with_paths> <remote_host> [remote_user] [local_directory]

# Function to display usage
usage() {
    echo "Usage: $0 <file_with_paths> <remote_host> [remote_user] [local_directory]"
    echo ""
    echo "Arguments:"
    echo "  file_with_paths   - File containing absolute paths to images (one per line). Don't leave empty lines."
    echo "  remote_host       - Remote server hostname/IP"
    echo "  remote_user       - Remote username (optional, defaults to current user)"
    echo "  local_directory   - Local directory to save images (optional, defaults to 'downloaded_images')"
    echo ""
    echo "Example:"
    echo "  $0 weapons_images_names.txt 10.20.0.30 mohammed.salti weapons_images"
    exit 1
}

# Check if minimum required arguments are provided
if [ $# -lt 2 ]; then
    usage
fi

# Parse arguments
PATHS_FILE="$1"
REMOTE_HOST="$2"
REMOTE_USER="${3:-$(whoami)}"  # Default to current user if not specified
LOCAL_DIR="${4:-downloaded_images}"  # Default directory name

# Validate input file exists
if [ ! -f "$PATHS_FILE" ]; then
    echo "Error: File '$PATHS_FILE' not found!"
    exit 1
fi

# Create local directory if it doesn't exist
if [ ! -d "$LOCAL_DIR" ]; then
    echo "Creating directory: $LOCAL_DIR"
    mkdir -p "$LOCAL_DIR"
else
    echo "Using existing directory: $LOCAL_DIR"
fi

# Count total files for progress tracking
TOTAL_FILES=$(wc -l < "$PATHS_FILE")
CURRENT_FILE=0

echo "Starting download of $TOTAL_FILES images from $REMOTE_USER@$REMOTE_HOST"
echo "Local directory: $(realpath "$LOCAL_DIR")"
echo ""

# Read the file line by line and download each image
while IFS= read -r remote_path; do
    # Skip empty lines
    if [ -z "$remote_path" ]; then
        continue
    fi
    
    # Increment counter
    ((CURRENT_FILE++))
    
    # Extract filename from the remote path
    filename=$(basename "$remote_path")
    
    # Create local path
    local_path="$LOCAL_DIR/$filename"
    
    # Download the file using scp, suppress output
    if ! scp -q "$REMOTE_USER@$REMOTE_HOST:$remote_path" "$local_path"; then
        # Print on a new line to avoid being overwritten by the progress bar
        echo -e "\nFailed to download: $filename"
    fi

    # Progress bar calculation
    # Scale to 50 characters width
    progress=$(( (CURRENT_FILE * 100) / TOTAL_FILES ))
    bar_length=$(( (progress * 50) / 100 ))
    
    # Draw the progress bar
    bar=$(printf "%-${bar_length}s" "=" | tr ' ' '=')
    space=$(printf "%-$((50 - bar_length))s" " ")
    
    # Use printf with \r to stay on the same line
    printf "\rProgress: [%s%s] %d%%" "$bar" "$space" "$progress"
    
done < "$PATHS_FILE"

# Print a final newline to move off the progress bar line
echo ""
echo ""
echo "Download complete!"
echo "Images saved to: $(realpath "$LOCAL_DIR")"

# Optional: Display summary
SUCCESS_COUNT=$(find "$LOCAL_DIR" -type f | wc -l)
echo "Successfully downloaded: $SUCCESS_COUNT/$TOTAL_FILES files"

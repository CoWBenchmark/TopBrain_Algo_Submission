#!/usr/bin/env bash

# Stop at first error
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

# Set default container name
container_tag="topbrain_algo_docker_which_task"

# Check if an argument is provided
if [ "$#" -eq 1 ]; then
    container_tag="$1"
fi

# build the container
docker build --progress=plain --no-cache --platform=linux/amd64 -t "$container_tag" "$SCRIPT_DIR"

# Get the build information from the Docker image tag
build_timestamp=$( docker inspect --format='{{ .Created }}' "$container_tag")

if [ -z "$build_timestamp" ]; then
    echo "Error: Failed to retrieve build information for container $container_tag"
    exit 1
fi

# Format the build information to remove special characters
formatted_build_info=$(date -d "$build_timestamp" +"%Y%m%d_%H%M%S")

# Set the output filename with timestamp and build information
output_filename="${SCRIPT_DIR}/${container_tag}_${formatted_build_info}.tar.gz"

# printenv

# Save the Docker container and gzip it
docker save "$container_tag" | gzip -c > "$output_filename"

printf "Container saved as: \e[32m${output_filename}\e[0m\n"

# Optionally package the model weights as a separate tarball
echo "============================================="
echo "STEP 3: Optionally package the model weights"
echo "============================================="
echo ""
echo "This step is optional."
echo "If you want to upload your model weights separately"
echo "from the container image, they can be packaged as a tarball here."
echo ""
echo "This can take a while."

output_tarball_name="${SCRIPT_DIR}/model.tar.gz"

tar -czf "$output_tarball_name" -C "${SCRIPT_DIR}/model" .

printf "./model folder saved as: model.tar.gz\n"
echo ""
echo "==== Done ===="
echo ""

echo "Optional: If you are uploading the model weights separately,"
echo "please upload model.tar.gz as a separate Model to your Algorithm."

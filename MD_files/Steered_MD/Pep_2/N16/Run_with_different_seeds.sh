#!/bin/bash

# Define variables
SOURCE_FOLDER="./template"    # The folder to be copied
DEST_FOLDER_PREFIX="seed" # Prefix for the destination folders
TARGET_FILE="./input-smd.dat"  # Path to the file within the copied folder
LINE_NUMBER=1                    # Line number where the randomSeed variable is located
COMMAND_TO_RUN="sbatch -A es_chab job_script.txt"    # The command to run after modifying the file
NUM_ITERATIONS=100                 # Number of times to perform the operation

# Function to generate a random number and replace in the target file
modify_file() {
    local file_path=$1
    local random_number=$((RANDOM % 100000 + 1)) # Generate a random number between 1 and 10000
    sed -i "${LINE_NUMBER}s/randomSeed equal [0-9]*/randomSeed equal ${random_number}/" "$file_path"
}

# Main loop
for i in $(seq 1 $NUM_ITERATIONS); do
    DEST_FOLDER="${DEST_FOLDER_PREFIX}_${i}"
    
    # Copy the folder
    cp -r "$SOURCE_FOLDER" "$DEST_FOLDER"
    
    # Modify the target file in the copied folder
    modify_file "${DEST_FOLDER}/${TARGET_FILE}"
    
    # Execute the command
    (cd "$DEST_FOLDER" && $COMMAND_TO_RUN)
    
    echo "Iteration $i completed."
done

echo "All iterations completed."

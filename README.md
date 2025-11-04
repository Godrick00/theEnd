# Player Limb Movement Detection

This project detects the movement of players' limbs from a video, saves the animations, and provides a CSV file with coordinates corresponding to each limb or characteristic point of the player.

## Setup

1.  **Install Python dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **FFmpeg Dependency:**
    This project requires FFmpeg to create the animation. A static build of FFmpeg is included in this repository. If you encounter any issues, you can download a static build for your system from [https://johnvansickle.com/ffmpeg/](https://johnvansickle.com/ffmpeg/) and place the `ffmpeg` and `ffprobe` executables in the root of this project.

## Usage

1.  **Run the pose detection script:**
    This script will download the video from the specified YouTube URL, process it to detect player poses, and save the keypoint data to `player_limb_coordinates.csv`.
    ```bash
    python detect_poses.py
    ```

2.  **Run the animation script:**
    This script will read the CSV file and generate an animation of the players' movements, saved as `player_movement_animation.mp4`.
    ```bash
    python animate_poses.py
    ```

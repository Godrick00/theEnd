import pandas as pd
import matplotlib.pyplot as plt
import os
import cv2

def animate_player_poses():
    df = pd.read_csv('player_limb_coordinates.csv')
    video_path = 'video_slowed.mp4'

    # Identify the two players who appear in the most frames
    player_counts = df['person_id'].value_counts()
    if len(player_counts) < 2:
        print("Warning: Less than two people detected in the video.")
        main_players = player_counts.index.tolist()
    else:
        main_players = player_counts.index[:2].tolist()

    print(f"Main players identified: {main_players}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    connections = [
        (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (5, 11),
        (6, 8), (7, 9), (8, 10), (11, 12), (11, 13), (12, 14),
        (13, 15), (14, 16)
    ]

    colors = {}
    if len(main_players) > 0:
        colors[main_players[0]] = 'red'
    if len(main_players) > 1:
        colors[main_players[1]] = 'green'

    if not os.path.exists('frames'):
        os.makedirs('frames')

    frame_number = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        fig, ax = plt.subplots(figsize=(width / 100, height / 100))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ax.imshow(frame)

        frame_data = df[df['frame'] == frame_number]

        person_ids_in_frame = frame_data['person_id'].unique()

        for person_id in [pid for pid in person_ids_in_frame if pid in main_players]:
            person_data = frame_data[frame_data['person_id'] == person_id]

            keypoints = {}
            for _, row in person_data.iterrows():
                keypoints[row['keypoint_id']] = (row['x'], row['y'])

            color = colors.get(person_id)
            if color is None:
                continue # Skip people who are not the main players

            for p1, p2 in connections:
                if p1 in keypoints and p2 in keypoints:
                    ax.plot([keypoints[p1][0], keypoints[p2][0]], [keypoints[p1][1], keypoints[p2][1]], color=color)

            for keypoint_id, (x, y) in keypoints.items():
                ax.plot(x, y, 'o', color=color, markersize=5)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(f'Frame {frame_number}')
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.grid(True)

        legend_handles = [plt.Line2D([0], [0], marker='o', color='w', label=f'Person {pid}',
                                     markerfacecolor=colors.get(pid), markersize=10)
                          for pid in sorted([pid for pid in person_ids_in_frame if pid in main_players])]
        if legend_handles:
            ax.legend(handles=legend_handles)

        plt.savefig(f'frames/frame_{frame_number:04d}.png')
        plt.close(fig)

        frame_number += 1
        if frame_number > df['frame'].max():
            break

    cap.release()
    print(f"Saved {frame_number} frames to the 'frames' directory.")

if __name__ == '__main__':
    animate_player_poses()

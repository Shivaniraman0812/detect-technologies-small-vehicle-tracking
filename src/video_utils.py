import cv2


def open_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    return cap


def create_video_writer(output_path, fps, width, height):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    return writer


def draw_tracks(frame, tracks):
    for track in tracks:
        x1, y1, x2, y2 = map(int, track["bbox"])

        track_id = track["track_id"]
        class_name = track["class_name"]
        confidence = track["confidence"]

        color = (0, 255, 0)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = f"ID {track_id} | {class_name} | {confidence:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    return frame


def draw_status(frame, frame_number, total_frames, fps):
    status = f"Frame: {frame_number}/{total_frames} | Processing FPS: {fps:.2f}"

    cv2.putText(
        frame,
        status,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    return frame

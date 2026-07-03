# file: app/gui.py
from __future__ import annotations

import sys
import time
from pathlib import Path
from shutil import copyfile
from threading import Lock

import cv2
import numpy as np
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.detector import DetectionConfig, FaceDetector
from app.protector import IdentityProtector, ProtectionConfig
from app.tracker import TemporalBoxMemory
from app.utils import build_output_path, ensure_parent_dir
from app.virtual_camera import VirtualCameraOutput
from app.webcam import open_webcam, process_webcam_frame


def open_video_capture(video_path: Path):
    backends = [cv2.CAP_FFMPEG, cv2.CAP_ANY]
    for backend in backends:
        capture = cv2.VideoCapture(str(video_path), backend)
        if capture.isOpened():
            return capture
        capture.release()
    return cv2.VideoCapture(str(video_path))


def frame_to_qimage(frame) -> QImage:
    rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    height, width, _channels = rgb_frame.shape
    bytes_per_line = rgb_frame.strides[0]
    return QImage(
        rgb_frame.data,
        width,
        height,
        bytes_per_line,
        QImage.Format.Format_RGB888,
    ).copy()


class WebcamWorker(QThread):
    frame_ready = Signal(QImage)
    status_changed = Signal(str)
    virtual_camera_status_changed = Signal(str)
    stopped = Signal()

    def __init__(
        self,
        camera_index: int = 0,
        persistence_frames: int = 8,
        virtual_camera_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.camera_index = camera_index
        self.persistence_frames = persistence_frames
        self._running = False
        self._settings_lock = Lock()
        self._mode = "blur"
        self._blur_kernel = 121
        self._virtual_camera_enabled = virtual_camera_enabled

    def set_mode(self, mode: str) -> None:
        with self._settings_lock:
            self._mode = mode

    def set_blur_kernel(self, blur_kernel: int) -> None:
        with self._settings_lock:
            self._blur_kernel = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1

    def set_virtual_camera_enabled(self, enabled: bool) -> None:
        with self._settings_lock:
            self._virtual_camera_enabled = enabled

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        detector = FaceDetector(DetectionConfig())
        protector = IdentityProtector(ProtectionConfig())
        memory = TemporalBoxMemory(max_missing_frames=self.persistence_frames)

        camera = open_webcam(self.camera_index)
        if not camera.isOpened():
            self.status_changed.emit(f"Could not open webcam at index {self.camera_index}")
            self.stopped.emit()
            return

        for _ in range(5):
            ok, _frame = camera.read()
            if not ok:
                break

        self._running = True
        frames_since_update = 0
        last_update = time.time()
        virtual_camera = VirtualCameraOutput()
        virtual_camera_error_reported = False

        try:
            while self._running:
                ok, frame = camera.read()
                if not ok:
                    self.status_changed.emit("Failed to read frame from webcam")
                    break

                with self._settings_lock:
                    protector.set_mode(self._mode)
                    protector.config.blur_kernel = self._blur_kernel
                    virtual_camera_enabled = self._virtual_camera_enabled

                protected, _detections, active_boxes = process_webcam_frame(
                    frame,
                    detector,
                    protector,
                    memory,
                )

                if virtual_camera_enabled:
                    if not virtual_camera.is_active and not virtual_camera_error_reported:
                        height, width = protected.shape[:2]
                        fps = camera.get(cv2.CAP_PROP_FPS)
                        try:
                            device = virtual_camera.start(width, height, fps)
                            self.virtual_camera_status_changed.emit(f"Virtual camera active: {device}")
                        except Exception as exc:
                            virtual_camera_error_reported = True
                            self.virtual_camera_status_changed.emit(f"Virtual camera unavailable: {exc}")
                    if virtual_camera.is_active:
                        try:
                            virtual_camera.send_bgr_frame(protected)
                        except Exception as exc:
                            virtual_camera.close()
                            virtual_camera_error_reported = True
                            self.virtual_camera_status_changed.emit(f"Virtual camera stopped: {exc}")
                elif virtual_camera.is_active:
                    virtual_camera.close()
                    virtual_camera_error_reported = False
                    self.virtual_camera_status_changed.emit("Virtual camera off")

                frames_since_update += 1
                now = time.time()
                if now - last_update >= 0.5:
                    fps = frames_since_update / (now - last_update)
                    self.status_changed.emit(f"Running - faces: {len(active_boxes)} - FPS: {fps:.1f}")
                    frames_since_update = 0
                    last_update = now

                self.frame_ready.emit(frame_to_qimage(protected))
        finally:
            virtual_camera.close()
            camera.release()
            self._running = False
            self.stopped.emit()


class VideoWorker(QThread):
    frame_ready = Signal(QImage)
    progress_changed = Signal(int)
    status_changed = Signal(str)
    finished_processing = Signal(Path)

    def __init__(self, input_path: Path, output_path: Path, mode: str, blur_kernel: int) -> None:
        super().__init__()
        self.input_path = input_path
        self.output_path = output_path
        self.mode = mode
        self.blur_kernel = blur_kernel
        self._stop_requested = False

    def stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        capture = open_video_capture(self.input_path)
        if not capture.isOpened():
            self.status_changed.emit(f"Could not open video: {self.input_path}")
            return

        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0

        frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        ensure_parent_dir(self.output_path)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.output_path), fourcc, fps, (frame_width, frame_height))
        if not writer.isOpened():
            capture.release()
            self.status_changed.emit(f"Failed to create output video: {self.output_path}")
            return

        detector = FaceDetector(DetectionConfig())
        protector = IdentityProtector(
            ProtectionConfig(mode=self.mode, blur_kernel=self.blur_kernel)
        )
        frames_processed = 0
        faces_detected_total = 0
        self._stop_requested = False

        try:
            while not self._stop_requested:
                ok, frame = capture.read()
                if not ok:
                    break

                boxes = detector.detect(frame)
                protected = protector.protect(frame, boxes)
                writer.write(protected)

                frames_processed += 1
                faces_detected_total += len(boxes)

                if total_frames > 0:
                    self.progress_changed.emit(min(100, int(frames_processed * 100 / total_frames)))

                if frames_processed == 1 or frames_processed % 10 == 0:
                    self.frame_ready.emit(frame_to_qimage(protected))
                    self.status_changed.emit(
                        f"Processing video - frame {frames_processed}"
                        f"{f'/{total_frames}' if total_frames > 0 else ''}"
                    )
        finally:
            capture.release()
            writer.release()

        if frames_processed == 0:
            self.status_changed.emit("No frames were processed")
            return

        if self._stop_requested:
            self.status_changed.emit(
                f"Stopped video processing early - frames: {frames_processed}, faces: {faces_detected_total}"
            )
            return

        self.progress_changed.emit(100)
        self.status_changed.emit(
            f"Saved video: {self.output_path.name} - frames: {frames_processed}, faces: {faces_detected_total}"
        )
        self.finished_processing.emit(self.output_path)


class PrivacyCamWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("PrivacyCam")
        self.worker: WebcamWorker | None = None
        self.video_worker: VideoWorker | None = None
        self.loaded_image = None
        self.processed_image = None
        self.loaded_video_path: Path | None = None
        self.processed_video_path: Path | None = None
        self.current_pixmap: QPixmap | None = None

        self.video_label = QLabel("Webcam stopped")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setScaledContents(False)
        self.video_label.setStyleSheet("background: #111; color: #ddd;")

        self.start_button = QPushButton("Start Webcam")
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.virtual_camera_checkbox = QCheckBox("Virtual Camera")

        self.open_image_button = QPushButton("Open Image")
        self.process_image_button = QPushButton("Process Image")
        self.save_image_button = QPushButton("Save Processed Image")
        self.process_image_button.setEnabled(False)
        self.save_image_button.setEnabled(False)

        self.open_video_button = QPushButton("Open Video")
        self.process_video_button = QPushButton("Process Video")
        self.save_video_button = QPushButton("Save Processed Video")
        self.process_video_button.setEnabled(False)
        self.save_video_button.setEnabled(False)

        self.mode_dropdown = QComboBox()
        self.mode_dropdown.addItems(["blur", "pixelate", "blackout"])

        self.blur_slider = QSlider(Qt.Orientation.Horizontal)
        self.blur_slider.setRange(3, 201)
        self.blur_slider.setSingleStep(2)
        self.blur_slider.setValue(121)

        self.blur_value = QLabel("121")
        self.status_label = QLabel("Ready")
        self.virtual_camera_status_label = QLabel("Virtual camera off")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        controls = QHBoxLayout()
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.virtual_camera_checkbox)
        controls.addWidget(self.open_image_button)
        controls.addWidget(self.process_image_button)
        controls.addWidget(self.save_image_button)
        controls.addWidget(self.open_video_button)
        controls.addWidget(self.process_video_button)
        controls.addWidget(self.save_video_button)
        controls.addWidget(QLabel("Mode"))
        controls.addWidget(self.mode_dropdown)
        controls.addWidget(QLabel("Blur strength"))
        controls.addWidget(self.blur_slider)
        controls.addWidget(self.blur_value)

        layout = QVBoxLayout()
        layout.addWidget(self.video_label)
        layout.addLayout(controls)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.virtual_camera_status_label)
        layout.addWidget(self.status_label)

        root = QWidget()
        root.setLayout(layout)
        self.setCentralWidget(root)

        self.start_button.clicked.connect(self.start_webcam)
        self.stop_button.clicked.connect(self.stop_webcam)
        self.open_image_button.clicked.connect(self.open_image)
        self.process_image_button.clicked.connect(self.process_loaded_image)
        self.save_image_button.clicked.connect(self.save_processed_image)
        self.open_video_button.clicked.connect(self.open_video)
        self.process_video_button.clicked.connect(self.process_loaded_video)
        self.save_video_button.clicked.connect(self.save_processed_video)
        self.mode_dropdown.currentTextChanged.connect(self.update_mode)
        self.blur_slider.valueChanged.connect(self.update_blur)
        self.virtual_camera_checkbox.toggled.connect(self.update_virtual_camera)

    def start_webcam(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return

        self.video_label.clear()
        self.video_label.setText("Starting webcam...")

        self.worker = WebcamWorker(
            virtual_camera_enabled=self.virtual_camera_checkbox.isChecked(),
        )
        self.worker.set_mode(self.mode_dropdown.currentText())
        self.worker.set_blur_kernel(self.blur_slider.value())
        self.worker.frame_ready.connect(self.update_frame)
        self.worker.status_changed.connect(self.status_label.setText)
        self.worker.virtual_camera_status_changed.connect(self.virtual_camera_status_label.setText)
        self.worker.stopped.connect(self.handle_stopped)
        self.worker.start()

        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_label.setText("Starting webcam...")
        if not self.virtual_camera_checkbox.isChecked():
            self.virtual_camera_status_label.setText("Virtual camera off")

    def stop_webcam(self) -> None:
        if self.worker is None:
            return

        worker = self.worker
        worker.stop()
        if not worker.wait(1500):
            self.status_label.setText("Webcam did not stop cleanly")
            return

        self.video_label.clear()
        self.video_label.setText("Webcam stopped")
        self.virtual_camera_status_label.setText("Virtual camera off")

    def open_image(self) -> None:
        image_path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Open Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if image_path:
            self.load_image(Path(image_path))

    def load_image(self, image_path: Path) -> None:
        frame = cv2.imread(str(image_path))
        if frame is None:
            self.status_label.setText(f"Could not read image: {image_path}")
            return

        self.stop_webcam()
        self.loaded_image = frame
        self.processed_image = None
        self.process_image_button.setEnabled(True)
        self.save_image_button.setEnabled(False)
        self.update_frame(frame_to_qimage(frame))
        self.status_label.setText(f"Loaded image: {image_path.name}")

    def process_loaded_image(self) -> None:
        if self.loaded_image is None:
            self.status_label.setText("Open an image first")
            return

        detector = FaceDetector(DetectionConfig())
        protector = IdentityProtector(
            ProtectionConfig(
                mode=self.mode_dropdown.currentText(),
                blur_kernel=self.blur_slider.value(),
            )
        )
        boxes = detector.detect(self.loaded_image)
        self.processed_image = protector.protect(self.loaded_image, boxes)
        self.update_frame(frame_to_qimage(self.processed_image))
        self.save_image_button.setEnabled(True)
        self.status_label.setText(f"Processed image - faces: {len(boxes)}")

    def save_processed_image(self) -> None:
        save_path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Processed Image",
            "protected_image.jpg",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if save_path:
            self.save_processed_image_to(Path(save_path))

    def save_processed_image_to(self, save_path: Path) -> bool:
        if self.processed_image is None:
            self.status_label.setText("Process an image before saving")
            return False

        ok = cv2.imwrite(str(save_path), self.processed_image)
        if not ok:
            self.status_label.setText(f"Failed to save image: {save_path}")
            return False

        self.status_label.setText(f"Saved image: {save_path.name}")
        return True

    def open_video(self) -> None:
        video_path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Open Video",
            "",
            "Videos (*.mp4 *.avi *.mov *.mkv *.webm)",
        )
        if video_path:
            self.load_video(Path(video_path))

    def load_video(self, video_path: Path) -> None:
        capture = open_video_capture(video_path)
        if not capture.isOpened():
            self.status_label.setText(f"Could not open video: {video_path}")
            return

        ok, frame = capture.read()
        capture.release()
        if not ok:
            self.status_label.setText(f"Could not read video frame: {video_path}")
            return

        self.stop_webcam()
        self.loaded_video_path = video_path
        self.processed_video_path = None
        self.process_video_button.setEnabled(True)
        self.save_video_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self.update_frame(frame_to_qimage(frame))
        self.status_label.setText(f"Loaded video: {video_path.name}")

    def process_loaded_video(self) -> None:
        if self.loaded_video_path is None:
            self.status_label.setText("Open a video first")
            return

        self.process_loaded_video_to(build_output_path(self.loaded_video_path))

    def process_loaded_video_to(self, output_path: Path) -> None:
        if self.loaded_video_path is None:
            self.status_label.setText("Open a video first")
            return

        if self.video_worker is not None and self.video_worker.isRunning():
            self.status_label.setText("Video processing is already running")
            return

        self.stop_webcam()
        self.progress_bar.setValue(0)
        self.process_video_button.setEnabled(False)
        self.save_video_button.setEnabled(False)
        self.status_label.setText("Starting video processing...")

        self.video_worker = VideoWorker(
            input_path=self.loaded_video_path,
            output_path=output_path,
            mode=self.mode_dropdown.currentText(),
            blur_kernel=self.blur_slider.value(),
        )
        self.video_worker.frame_ready.connect(self.update_frame)
        self.video_worker.progress_changed.connect(self.progress_bar.setValue)
        self.video_worker.status_changed.connect(self.status_label.setText)
        self.video_worker.finished_processing.connect(self.handle_video_finished)
        self.video_worker.finished.connect(self.handle_video_worker_stopped)
        self.video_worker.start()

    def handle_video_finished(self, output_path: Path) -> None:
        self.processed_video_path = output_path
        self.save_video_button.setEnabled(True)

    def handle_video_worker_stopped(self) -> None:
        self.process_video_button.setEnabled(self.loaded_video_path is not None)
        self.video_worker = None

    def save_processed_video(self) -> None:
        if self.processed_video_path is None:
            self.status_label.setText("Process a video before saving")
            return

        save_path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Processed Video Copy",
            self.processed_video_path.name,
            "Videos (*.mp4 *.avi *.mov *.mkv *.webm)",
        )
        if save_path:
            self.save_processed_video_to(Path(save_path))

    def save_processed_video_to(self, save_path: Path) -> bool:
        if self.processed_video_path is None:
            self.status_label.setText("Process a video before saving")
            return False

        ensure_parent_dir(save_path)
        copyfile(self.processed_video_path, save_path)
        self.status_label.setText(f"Saved video copy: {save_path.name}")
        return True

    def update_mode(self, mode: str) -> None:
        if self.worker is not None:
            self.worker.set_mode(mode)

    def update_blur(self, value: int) -> None:
        odd_value = value if value % 2 == 1 else value + 1
        if odd_value != value:
            self.blur_slider.blockSignals(True)
            self.blur_slider.setValue(odd_value)
            self.blur_slider.blockSignals(False)
        self.blur_value.setText(str(odd_value))
        if self.worker is not None:
            self.worker.set_blur_kernel(odd_value)

    def update_virtual_camera(self, enabled: bool) -> None:
        if self.worker is not None:
            self.worker.set_virtual_camera_enabled(enabled)
        if not enabled:
            self.virtual_camera_status_label.setText("Virtual camera off")
        elif self.worker is None:
            self.virtual_camera_status_label.setText("Virtual camera will start with webcam")
        else:
            self.virtual_camera_status_label.setText("Starting virtual camera...")

    def update_frame(self, image: QImage) -> None:
        pixmap = QPixmap.fromImage(image)
        if pixmap.isNull():
            self.status_label.setText("Failed to render frame")
            return

        scaled = pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.current_pixmap = scaled
        self.video_label.setPixmap(self.current_pixmap)

    def handle_stopped(self) -> None:
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.worker = None
        self.virtual_camera_status_label.setText("Virtual camera off")
        self.status_label.setText("Stopped")

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(1500)

        if self.video_worker is not None:
            self.video_worker.stop()
            self.video_worker.wait(1500)

        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    window = PrivacyCamWindow()
    window.resize(900, 620)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

"""
=============================================================================
  Real-Time Face Detection Application
  ---------------------------------------
  Uses OpenCV and Haar Cascade classifier to detect faces in real time
  via the computer's webcam.

  Features:
    - Auto-installs OpenCV if not present
    - Grayscale conversion for faster detection
    - Green bounding boxes around detected faces
    - Live face count overlay
    - FPS counter overlay
    - Graceful error handling (missing XML, webcam issues, install failures)
    - Press ESC to exit

  Project Layout:
    face_detection/
    ├── haarcascade_frontalface_default.xml   ← Haar Cascade model file
    └── face_detection.py                     ← This script

  Setup & Run:
    1. Place both files in the same folder.
    2. Open a terminal in that folder.
    3. Run:  python face_detection.py
    4. Press ESC to stop.
=============================================================================
"""

# ---------------------------------------------------------------------------
# 1. STANDARD LIBRARY IMPORTS
#    These modules are part of Python's built-in library — no installation
#    needed.
# ---------------------------------------------------------------------------
import sys          # Used to exit the program on critical errors
import os           # Used to check whether the XML file exists on disk
import time         # Used to calculate elapsed time for FPS measurement
import subprocess   # Used to invoke pip when auto-installing OpenCV


# ---------------------------------------------------------------------------
# 2. AUTO-INSTALL OPENCV IF MISSING
#    We try importing cv2 (the OpenCV Python binding).  If it is absent we
#    install it automatically via pip, then import it again.
# ---------------------------------------------------------------------------

def install_opencv() -> bool:
    """
    Attempt to install the 'opencv-python' package via pip.

    Returns
    -------
    bool
        True  — installation succeeded.
        False — installation failed.
    """
    print("[INFO] opencv-python not found. Attempting auto-install …")
    try:
        # subprocess.check_call raises CalledProcessError on non-zero exit code
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "opencv-python"],
            stdout=subprocess.DEVNULL,   # suppress pip's verbose output
            stderr=subprocess.DEVNULL,
        )
        print("[INFO] opencv-python installed successfully.")
        return True
    except subprocess.CalledProcessError as err:
        print(f"[ERROR] Auto-install failed: {err}")
        return False


def import_opencv():
    """
    Import cv2.  If not available, try installing it first.

    Returns
    -------
    module
        The cv2 module object.

    Raises
    ------
    SystemExit
        If OpenCV cannot be imported even after installation.
    """
    try:
        import cv2  # noqa: PLC0415
        return cv2
    except ImportError:
        # First attempt failed — try installing
        if install_opencv():
            try:
                import cv2  # noqa: PLC0415
                return cv2
            except ImportError:
                print("[ERROR] OpenCV still unavailable after install.")
                sys.exit(1)
        else:
            print(
                "[ERROR] Could not install OpenCV automatically.\n"
                "        Please run:  pip install opencv-python"
            )
            sys.exit(1)


# Perform the import (with auto-install fallback)
cv2 = import_opencv()


# ---------------------------------------------------------------------------
# 3. CONFIGURATION CONSTANTS
#    Centralised settings — easy to tweak without touching logic code.
# ---------------------------------------------------------------------------

# Path to Haar Cascade XML (same folder as this script)
CASCADE_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "haarcascade_frontalface_default.xml",
)

# Webcam device index (0 = default/first webcam)
WEBCAM_INDEX: int = 0

# Haar Cascade detection parameters
SCALE_FACTOR: float = 1.1    # How much the image size is reduced at each scale
MIN_NEIGHBORS: int  = 5      # Minimum neighbours each rectangle should retain
MIN_FACE_SIZE: tuple = (30, 30)  # Minimum possible object size (pixels)

# Visual overlay settings
BOX_COLOR:        tuple = (0, 255, 0)   # Green  (BGR format — OpenCV convention)
BOX_THICKNESS:    int   = 2             # Bounding-box line width in pixels
TEXT_COLOR:       tuple = (0, 255, 0)   # Green text
TEXT_FONT         = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE:       float = 0.7
TEXT_THICKNESS:   int   = 2

# Window title shown in the OS title bar
WINDOW_TITLE: str = "Real-Time Face Detection  |  Press ESC to quit"


# ---------------------------------------------------------------------------
# 4. HAAR CASCADE LOADER
# ---------------------------------------------------------------------------

def load_cascade(cascade_path: str) -> cv2.CascadeClassifier:
    """
    Load the Haar Cascade classifier from *cascade_path*.

    Parameters
    ----------
    cascade_path : str
        Absolute path to the .xml cascade file.

    Returns
    -------
    cv2.CascadeClassifier
        The loaded classifier object.

    Raises
    ------
    SystemExit
        If the file is missing or the classifier fails to load.
    """
    print("[INFO] Loading Haar Cascade …")

    # Check the file actually exists before OpenCV tries to open it
    if not os.path.isfile(cascade_path):
        print(
            f"[ERROR] Cascade file not found: {cascade_path}\n"
            f"        Place 'haarcascade_frontalface_default.xml' in the same "
            f"folder as face_detection.py"
        )
        sys.exit(1)

    classifier = cv2.CascadeClassifier(cascade_path)

    # OpenCV returns an empty classifier (not None) on failure
    if classifier.empty():
        print(
            f"[ERROR] Failed to load cascade from: {cascade_path}\n"
            f"        The file may be corrupt.  Re-download it from:\n"
            f"        https://github.com/opencv/opencv/tree/master/data/haarcascades"
        )
        sys.exit(1)

    print("[INFO] Haar Cascade loaded successfully.")
    return classifier


# ---------------------------------------------------------------------------
# 5. WEBCAM INITIALISER
# ---------------------------------------------------------------------------

def open_webcam(index: int) -> cv2.VideoCapture:
    """
    Open the webcam at the given device *index*.

    Parameters
    ----------
    index : int
        OS device index (0 = first/default camera).

    Returns
    -------
    cv2.VideoCapture
        An opened capture object ready for frame reading.

    Raises
    ------
    SystemExit
        If the webcam cannot be accessed.
    """
    print(f"[INFO] Opening Webcam (device index {index}) …")

    cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        print(
            f"[ERROR] Cannot access webcam at index {index}.\n"
            f"        • Make sure your camera is connected and not in use by "
            f"another application.\n"
            f"        • Try changing WEBCAM_INDEX in the script (e.g. 1 or 2)."
        )
        sys.exit(1)

    print("[INFO] Webcam opened successfully.")
    return cap


# ---------------------------------------------------------------------------
# 6. FACE DETECTION  (per-frame)
# ---------------------------------------------------------------------------

def detect_faces(
    gray_frame,
    classifier: cv2.CascadeClassifier,
) -> list:
    """
    Run Haar Cascade face detection on a grayscale frame.

    Parameters
    ----------
    gray_frame : numpy.ndarray
        Single-channel (grayscale) image array.
    classifier : cv2.CascadeClassifier
        Pre-loaded Haar Cascade classifier.

    Returns
    -------
    list of (x, y, w, h) tuples
        Each tuple describes one detected face region.
    """
    faces = classifier.detectMultiScale(
        gray_frame,
        scaleFactor=SCALE_FACTOR,
        minNeighbors=MIN_NEIGHBORS,
        minSize=MIN_FACE_SIZE,
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    # detectMultiScale returns an empty tuple when no faces are found
    return faces if len(faces) > 0 else []


# ---------------------------------------------------------------------------
# 7. FRAME ANNOTATION
#    Draw bounding boxes and overlay text onto the colour frame.
# ---------------------------------------------------------------------------

def annotate_frame(frame, faces: list, fps: float) -> None:
    """
    Draw bounding boxes around *faces* and overlay status text on *frame*.

    Modifies *frame* **in-place** (no return value needed).

    Parameters
    ----------
    frame : numpy.ndarray
        Full-colour (BGR) frame to annotate.
    faces : list
        List of (x, y, w, h) tuples from :func:`detect_faces`.
    fps : float
        Frames-per-second value to display.
    """
    # --- 7a. Draw a green rectangle around every detected face ---------------
    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),          # Top-left corner
            (x + w, y + h),  # Bottom-right corner
            BOX_COLOR,
            BOX_THICKNESS,
        )

    # --- 7b. Face count label (top-left) -------------------------------------
    face_count_text = f"Faces: {len(faces)}"
    cv2.putText(
        frame,
        face_count_text,
        (10, 35),             # Position: 10 px from left, 35 px from top
        TEXT_FONT,
        TEXT_SCALE,
        TEXT_COLOR,
        TEXT_THICKNESS,
        cv2.LINE_AA,          # Anti-aliased rendering for smoother text
    )

    # --- 7c. FPS label (top-right) -------------------------------------------
    fps_text = f"FPS: {fps:.1f}"
    # Calculate x-position so the text is right-aligned with a 10 px margin
    (text_w, _), _ = cv2.getTextSize(fps_text, TEXT_FONT, TEXT_SCALE, TEXT_THICKNESS)
    frame_width = frame.shape[1]
    fps_x = frame_width - text_w - 10

    cv2.putText(
        frame,
        fps_text,
        (fps_x, 35),
        TEXT_FONT,
        TEXT_SCALE,
        TEXT_COLOR,
        TEXT_THICKNESS,
        cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# 8. FPS CALCULATOR
# ---------------------------------------------------------------------------

class FPSCounter:
    """
    Rolling FPS counter.

    Tracks the last N frame timestamps and computes a smoothed FPS value,
    which avoids the erratic jumps of a simple frame-to-frame calculation.
    """

    def __init__(self, window_size: int = 30):
        """
        Parameters
        ----------
        window_size : int
            Number of recent frames to average over (default 30).
        """
        self._timestamps: list = []
        self._window: int = window_size

    def tick(self) -> float:
        """
        Record the current timestamp and return the rolling FPS.

        Returns
        -------
        float
            Frames per second averaged over the last *window_size* frames.
            Returns 0.0 if fewer than 2 samples have been recorded.
        """
        now = time.perf_counter()
        self._timestamps.append(now)

        # Keep only the most recent *window_size* timestamps
        if len(self._timestamps) > self._window:
            self._timestamps.pop(0)

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0


# ---------------------------------------------------------------------------
# 9. MAIN DETECTION LOOP
# ---------------------------------------------------------------------------

def run_detection(
    cap: cv2.VideoCapture,
    classifier: cv2.CascadeClassifier,
) -> None:
    """
    Run the real-time face detection loop until the user presses ESC.

    Steps per frame
    ---------------
    1. Capture a frame from the webcam.
    2. Convert it to grayscale (faster detection, same accuracy).
    3. Detect faces using the Haar Cascade.
    4. Draw bounding boxes and overlay text.
    5. Display the annotated frame.
    6. Exit the loop when ESC (key code 27) is pressed.

    Parameters
    ----------
    cap : cv2.VideoCapture
        Opened webcam capture object.
    classifier : cv2.CascadeClassifier
        Pre-loaded Haar Cascade classifier.
    """
    print("[INFO] Face Detection Started … (Press ESC to quit)")

    fps_counter = FPSCounter(window_size=30)

    while True:
        # --- 9a. Read frame from webcam --------------------------------------
        ret, frame = cap.read()

        if not ret or frame is None:
            # 'ret' is False when the camera disconnects mid-session
            print("[WARNING] Failed to grab frame — camera may have disconnected.")
            break

        # --- 9b. Convert to grayscale ----------------------------------------
        #   Haar Cascades operate on grayscale images.  Converting reduces
        #   computation while keeping detection accuracy the same.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Optional: equalise histogram for better detection in low-light
        gray = cv2.equalizeHist(gray)

        # --- 9c. Detect faces -------------------------------------------------
        faces = detect_faces(gray, classifier)

        # --- 9d. Compute FPS --------------------------------------------------
        fps = fps_counter.tick()

        # --- 9e. Annotate frame -----------------------------------------------
        annotate_frame(frame, faces, fps)

        # --- 9f. Display the annotated frame ----------------------------------
        cv2.imshow(WINDOW_TITLE, frame)

        # --- 9g. Key handling — ESC exits (waitKey returns -1 if no key) -----
        key = cv2.waitKey(1) & 0xFF  # waitKey(1): poll every ~1 ms
        if key == 27:                # 27 = ESC key
            print("[INFO] ESC pressed — stopping detection.")
            break


# ---------------------------------------------------------------------------
# 10. CLEAN-UP HELPER
# ---------------------------------------------------------------------------

def cleanup(cap: cv2.VideoCapture) -> None:
    """
    Release the webcam and close all OpenCV windows.

    Parameters
    ----------
    cap : cv2.VideoCapture
        The capture object to release.
    """
    print("[INFO] Releasing webcam …")
    cap.release()

    print("[INFO] Closing display windows …")
    cv2.destroyAllWindows()

    print("[INFO] Done.  Goodbye!")


# ---------------------------------------------------------------------------
# 11. ENTRY POINT
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Orchestrate all steps:
      1. Load the Haar Cascade classifier.
      2. Open the webcam.
      3. Run the detection loop.
      4. Clean up resources on exit.
    """
    print("=" * 60)
    print("  Real-Time Face Detection — OpenCV + Haar Cascade")
    print("=" * 60)

    # Step 1: Load cascade
    classifier = load_cascade(CASCADE_PATH)

    # Step 2: Open webcam
    cap = open_webcam(WEBCAM_INDEX)

    try:
        # Step 3: Detection loop (blocks until ESC is pressed or camera error)
        run_detection(cap, classifier)
    except KeyboardInterrupt:
        # Allow Ctrl+C as an alternative exit method
        print("\n[INFO] Interrupted by user (Ctrl+C).")
    finally:
        # Step 4: Always clean up, even on unexpected exceptions
        cleanup(cap)


# ---------------------------------------------------------------------------
# Standard Python entry-point guard:
# This block only executes when the script is run directly
# (not when it is imported as a module by another script).
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()

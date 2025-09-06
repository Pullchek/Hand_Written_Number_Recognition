# Number recognition.py

This is a Python program that recognizes digits drawn by hand gestures. The program uses OpenCV and MediaPipe to detect hand movements from the camera and recognizes the digit you draw using template matching and geometric analysis.

## Features

- **Hand Tracking via Camera:** Detects hand and finger movements using MediaPipe.
- **Drawing Area:** You can draw a digit on the screen by raising your index finger.
- **Template Matching:** The drawn shape is compared with predefined digit templates.
- **Geometric Analysis:** Additional evaluation based on geometric features of the drawing (closure, corners, ratios).
- **Voting System:** Combines the results of template matching and rule-based analysis for improved accuracy.
- **User Interface:** Displays drawing status, recognized digit, and confidence level on the screen.

## Usage Instructions

```
==================================================
INSTRUCTIONS:
- Point INDEX FINGER UP to draw
- Make fist to stop drawing
- Press 'r' to RECOGNIZE the digit
- Press 'c' to CLEAR canvas
- Press 'q' to QUIT
==================================================
```

## Main Components of the Code

- `HandwrittenDigitRecognizer` class:
  - **Detects and processes hand movements**
  - **Collects drawing points**
  - **Creates digit templates**
  - **Converts the drawn shape into a digit**
  - **Displays the result on the screen**

- `create_digit_templates`: Generates mathematical templates for digits 0-9.
- `preprocess_and_standardize`: Normalizes the drawing and prepares it for comparison with templates.
- `template_matching`: Matches the drawing with templates.
- `analyze_geometric_features`: Extracts geometric features of the drawing.
- `rule_based_classification`: Makes digit predictions based on geometric features using rules.
- `voting_system`: Combines results from different algorithms.
- `run`: Captures video from the camera, processes hand movements, and provides the user interface.

## Requirements

- Python 3.x
- OpenCV (`cv2`)
- MediaPipe (`mediapipe`)
- NumPy (`numpy`)

For installation:

```bash
pip install opencv-python mediapipe numpy
```

## Running the Program

```bash
python Number_Recognition.py
```

## License

This code is for educational and experimental purposes. You may use it as you wish.

## Notes

- The code includes various debug outputs and UI notifications.
- Both template matching and geometric analysis are used to improve recognition accuracy.
- You can modify the digit templates or algorithm parameters as needed.


## Attention

- This project is still in progress,so please inform us about the bugs you face ASAP.

- Thank You.
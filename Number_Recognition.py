
import cv2
import mediapipe as mp
import numpy as np
import math


class HandwrittenDigitRecognizer:

    def __init__(self):
        print("Initializing Handwritten Digit Recognizer (UPDATED)")

        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )

        # Drawing variables
        self.canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        self.drawing = False
        self.prev_x, self.prev_y = 0, 0
        self.drawing_points = []

        # Recognition variables
        self.recognized_digit = -1
        self.confidence_level = "none"

        # Create templates
        self.templates = self.create_digit_templates()

        print("System ready! Templates created for digits 0-9 (improved)")
        self.print_instructions()

    def print_instructions(self):
        print("\n" + "=" * 50)
        print("INSTRUCTIONS:")
        print("- Point INDEX FINGER UP to draw")
        print("- Make fist to stop drawing")
        print("- Press 'r' to RECOGNIZE the digit")
        print("- Press 'c' to CLEAR canvas")
        print("- Press 'q' to QUIT")
        print("=" * 50 + "\n")

    def create_digit_templates(self):
        """Create mathematical templates for digits 0-9"""
        templates = {}
        size = (100, 100)

        # Digit 0
        template = np.zeros(size, dtype=np.uint8)
        cv2.ellipse(template, (50, 50), (30, 40), 0, 0, 360, 255, 3)
        templates[0] = template

        # Digit 1
        template = np.zeros(size, dtype=np.uint8)
        cv2.line(template, (50, 20), (50, 80), 255, 3)
        cv2.line(template, (40, 30), (50, 20), 255, 3)
        templates[1] = template

        # Digit 2
        template = np.zeros(size, dtype=np.uint8)
        cv2.ellipse(template, (50, 35), (25, 15), 0, 0, 180, 255, 3)
        cv2.line(template, (25, 35), (75, 65), 255, 3)
        cv2.line(template, (25, 80), (75, 80), 255, 3)
        templates[2] = template

        # Digit 3
        template = np.zeros(size, dtype=np.uint8)
        cv2.ellipse(template, (50, 35), (25, 15), 0, 270, 90, 255, 3)
        cv2.ellipse(template, (50, 65), (25, 15), 0, 270, 90, 255, 3)
        cv2.line(template, (50, 20), (75, 35), 255, 3)
        templates[3] = template

        # Digit 4
        template = np.zeros(size, dtype=np.uint8)
        cv2.line(template, (30, 20), (30, 55), 255, 3)
        cv2.line(template, (30, 55), (70, 55), 255, 3)
        cv2.line(template, (60, 20), (60, 80), 255, 3)
        templates[4] = template

        # Digit 5
        template = np.zeros(size, dtype=np.uint8)
        cv2.line(template, (25, 20), (75, 20), 255, 3)
        cv2.line(template, (25, 20), (25, 50), 255, 3)
        cv2.line(template, (25, 50), (65, 50), 255, 3)
        cv2.ellipse(template, (50, 65), (25, 15), 0, 270, 90, 255, 3)
        templates[5] = template

        # Digit 6
        template = np.zeros(size, dtype=np.uint8)
        cv2.ellipse(template, (50, 60), (25, 20), 0, 0, 360, 255, 3)
        cv2.line(template, (35, 20), (35, 50), 255, 3)
        templates[6] = template

        # Digit 7
        template = np.zeros(size, dtype=np.uint8)
        cv2.line(template, (25, 25), (75, 25), 255, 3)
        cv2.line(template, (75, 25), (35, 80), 255, 3)
        templates[7] = template

        # Digit 8
        template = np.zeros(size, dtype=np.uint8)
        cv2.ellipse(template, (50, 35), (20, 15), 0, 0, 360, 255, 3)
        cv2.ellipse(template, (50, 65), (25, 15), 0, 0, 360, 255, 3)
        templates[8] = template

        # Digit 9
        template = np.zeros(size, dtype=np.uint8)
        cv2.ellipse(template, (50, 40), (25, 20), 0, 0, 360, 255, 3)
        cv2.line(template, (65, 50), (65, 80), 255, 3)
        templates[9] = template

        return templates

    def preprocess_and_standardize(self, digit_image):
        """Binary threshold, crop to bounding box, resize preserving aspect ratio and pad to 100x100.
           Returns (100x100 image, bbox) or (None, None) if empty."""
        if digit_image is None:
            return None, None

        # Binary threshold
        _, bw = cv2.threshold(digit_image, 50, 255, cv2.THRESH_BINARY)

        ys, xs = np.where(bw > 0)
        if len(xs) == 0:
            return None, None

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()

        pad = 10
        x_min = max(x_min - pad, 0)
        y_min = max(y_min - pad, 0)
        x_max = min(x_max + pad, bw.shape[1] - 1)
        y_max = min(y_max + pad, bw.shape[0] - 1)

        crop = bw[y_min:y_max + 1, x_min:x_max + 1]
        h, w = crop.shape
        # scale so the larger side becomes 90 px (leave padding in 100x100)
        scale = 90.0 / max(h, w)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((100, 100), dtype=np.uint8)
        start_x = (100 - new_w) // 2
        start_y = (100 - new_h) // 2
        canvas[start_y:start_y + new_h, start_x:start_x + new_w] = resized

        # Small morphological closing to seal tiny gaps (helps loops)
        kernel = np.ones((3, 3), np.uint8)
        canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, kernel)

        return canvas, (x_min, y_min, x_max, y_max)

    def template_matching(self, drawn_image):
        """Improved template matching:
           - preprocess (crop + pad)
           - use cv2.matchTemplate (correlation) + cv2.matchShapes (contour similarity)
           - combine scores into [0..1] similarity"""
        pre, _ = self.preprocess_and_standardize(drawn_image)
        if pre is None:
            return -1, 0.0

        best_match = -1
        best_score = -1.0

        # Ensure binary uint8
        _, pre_bin = cv2.threshold(pre, 50, 255, cv2.THRESH_BINARY)

        for digit, template in self.templates.items():
            _, tpl = cv2.threshold(template, 50, 255, cv2.THRESH_BINARY)

            # matchTemplate (both 100x100) -> single correlation value
            try:
                res = cv2.matchTemplate(pre_bin, tpl, cv2.TM_CCOEFF_NORMED)
                _, corr_score, _, _ = cv2.minMaxLoc(res)
            except Exception:
                corr_score = -1.0

            # matchShapes using largest contour from each
            cnts_t, _ = cv2.findContours(tpl.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts_i, _ = cv2.findContours(pre_bin.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            sim_ms = 0.0
            if cnts_t and cnts_i:
                # pick largest contour (area)
                T = max(cnts_t, key=cv2.contourArea)
                I = max(cnts_i, key=cv2.contourArea)
                try:
                    mscore = cv2.matchShapes(T, I, cv2.CONTOURS_MATCH_I1, 0.0)  # smaller is better
                    sim_ms = 1.0 / (1.0 + mscore)  # convert to similarity in (0,1]
                except Exception:
                    sim_ms = 0.0

            # Weighted combination (tweak weights if needed)
            combined = 0.6 * max(0.0, corr_score) + 0.4 * sim_ms

            if combined > best_score:
                best_score = combined
                best_match = digit

        return best_match, float(best_score)

    def analyze_geometric_features(self, points):
        """Extract geometric features from drawing points (improved closure test)"""
        if len(points) < 10:
            return {}

        points_array = np.array(points, dtype=np.float32)

        # Bounding box
        x_min, y_min = np.min(points_array, axis=0)
        x_max, y_max = np.max(points_array, axis=0)
        width = x_max - x_min
        height = y_max - y_min
        aspect_ratio = width / max(height, 1.0)

        # Closure analysis: use relative threshold
        start_point = points_array[0]
        end_point = points_array[-1]
        closure_distance = np.linalg.norm(start_point - end_point)
        is_closed = closure_distance < max(width, height) * 0.12  # 12% of max side

        # Corner detection (smoothed)
        corners = self.count_corners(points_array)

        # Path length
        total_length = 0.0
        for i in range(1, len(points_array)):
            total_length += np.linalg.norm(points_array[i] - points_array[i - 1])

        return {
            'aspect_ratio': aspect_ratio,
            'is_closed': is_closed,
            'corners': corners,
            'width': width,
            'height': height,
            'closure_distance': closure_distance,
            'path_length': total_length
        }

    def count_corners(self, points):
        """Count significant direction changes (smoothed and more robust)."""
        pts = np.array(points, dtype=np.float32)
        if pts.shape[0] < 6:
            return 0

        # Smooth coordinates with small moving average
        kernel_size = 3
        k = np.ones(kernel_size) / kernel_size
        xs = np.convolve(pts[:, 0], k, mode='same')
        ys = np.convolve(pts[:, 1], k, mode='same')
        smooth = np.column_stack((xs, ys))

        corners = 0
        for i in range(2, len(smooth) - 2):
            v1 = smooth[i] - smooth[i - 2]
            v2 = smooth[i + 2] - smooth[i]
            if np.linalg.norm(v1) < 5 or np.linalg.norm(v2) < 5:
                continue
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle)
            # angle threshold ~ 70 degrees (1.22 rad) -> count as corner
            if angle > 1.22:
                corners += 1

        return corners

    def rule_based_classification(self, features):
        """Apply hand-crafted rules (improved with contour count & relative thresholds)"""
        if not features:
            return -1

        aspect_ratio = features.get('aspect_ratio', 1.0)
        is_closed = features.get('is_closed', False)
        corners = features.get('corners', 0)
        width = features.get('width', 1.0)
        height = features.get('height', 1.0)
        num_contours = features.get('num_contours', None)

        # If we have explicit contour count, prefer it for 8 detection
        if num_contours is not None:
            if num_contours >= 2:
                # ensure contours are not tiny noise
                return 8
            # If exactly 1 closed contour and aspect ~1 => 0 or 6/9; use corners to split
            if num_contours == 1 and is_closed and 0.6 <= aspect_ratio <= 1.5:
                if corners <= 2:
                    return 0
                elif corners >= 5:
                    return 8  # fallback
                else:
                    return 6

        # General rules (fallbacks)
        # Tall, thin -> 1
        if aspect_ratio < 0.55 and height > width * 1.4:
            return 1

        # Very wide -> 7 (diagonal + top) when width >> height
        if aspect_ratio > 1.8:
            return 7

        # Circular/oval shapes (0, 6, 8, 9)
        if is_closed and 0.6 <= aspect_ratio <= 1.5:
            if corners <= 2:
                return 0
            elif corners >= 5:
                return 8
            else:
                return 6

        # Many corners/zigzag (2,3,5)
        if corners >= 4:
            if aspect_ratio > 1.2:
                return 2
            else:
                return 3

        # Angular, not closed (4,7)
        if corners >= 2 and not is_closed:
            if aspect_ratio > 1.1:
                return 7
            else:
                return 4

        return -1

    def voting_system(self, template_result, template_score, rule_result):
        """Combine results from different algorithms"""
        # High confidence: Both agree
        if template_result == rule_result and template_result != -1:
            return template_result, "HIGH"

        # Medium confidence: Template is confident
        elif template_result != -1 and template_score > 0.5:
            return template_result, "MEDIUM"

        # Low confidence: Rule result only
        elif rule_result != -1:
            return rule_result, "LOW"

        # No confidence: Neither is sure
        else:
            return -1, "NONE"

    def is_finger_up(self, landmarks):
        """Check if index finger is extended"""
        if len(landmarks) < 9:
            return False
        tip_y = landmarks[8][1]
        pip_y = landmarks[6][1]
        return tip_y < pip_y

    def recognize_digit(self):
        """Main recognition function - combines improved preprocessing, contour analysis and matching"""
        if len(self.drawing_points) < 8:
            return -1, "NONE"

        # Create image from drawing points (grayscale)
        digit_image = np.zeros((480, 640), dtype=np.uint8)
        for i in range(1, len(self.drawing_points)):
            cv2.line(digit_image,
                     tuple(map(int, self.drawing_points[i - 1])),
                     tuple(map(int, self.drawing_points[i])),
                     255, 8)  # thicker line for stability

        # Preprocess (crop/resize)
        pre, bbox = self.preprocess_and_standardize(digit_image)
        if pre is None:
            return -1, "NONE"

        # Count contours on preprocessed image
        cnts, _ = cv2.findContours(pre.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        num_contours = len(cnts)

        # extract features (from points) and add contour count
        features = self.analyze_geometric_features(self.drawing_points)
        features['num_contours'] = num_contours

        # Template matching & rule-based
        template_result, template_score = self.template_matching(digit_image)
        rule_result = self.rule_based_classification(features)
        final_result, confidence = self.voting_system(template_result, template_score, rule_result)

        # Debug prints (helpful while tuning)
        print(f"[DEBUG] template_res={template_result} score={template_score:.3f}, rule_res={rule_result}," 
              f"num_cnts={num_contours}, corners={features.get('corners')}, aspect={features.get('aspect_ratio'):.2f}")

        return final_result, confidence

    def run(self):
        """Main application loop"""
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: Could not open camera")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape

            # Process with MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)

            # Handle hand detection
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                    # Get landmarks
                    landmarks = [[lm.x, lm.y] for lm in hand_landmarks.landmark]

                    if self.is_finger_up(landmarks):
                        x = int(landmarks[8][0] * w)
                        y = int(landmarks[8][1] * h)

                        cv2.circle(frame, (x, y), 15, (0, 255, 0), -1)  # Green = drawing

                        if self.drawing:
                            cv2.line(self.canvas, (self.prev_x, self.prev_y), (x, y), (0, 255, 255), 6)
                            self.drawing_points.append([x, y])
                        else:
                            self.drawing = True
                            self.drawing_points = [[x, y]]

                        self.prev_x, self.prev_y = x, y
                    else:
                        cv2.circle(frame, (int(landmarks[8][0] * w), int(landmarks[8][1] * h)), 15, (0, 0, 255),
                                   -1)  # Red = not drawing
                        self.drawing = False
            else:
                self.drawing = False

            # Combine frame and canvas
            combined = cv2.addWeighted(frame, 0.6, self.canvas, 0.4, 0)

            # Add UI elements
            status = "DRAWING" if self.drawing else "READY"
            color = (0, 255, 0) if self.drawing else (255, 255, 255)
            cv2.putText(combined, f"Status: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Show recognition result
            if self.recognized_digit != -1:
                cv2.putText(combined, f"Recognized: {self.recognized_digit}", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                cv2.putText(combined, f"Confidence: {self.confidence_level}", (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Instructions
            cv2.putText(combined, "Point finger UP to draw | 'r' = recognize | 'c' = clear | 'q' = quit",
                        (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow('Handwritten Digit Recognition', combined)

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.canvas = np.zeros((480, 640, 3), dtype=np.uint8)
                self.drawing_points = []
                self.recognized_digit = -1
                print("Canvas cleared!")
            elif key == ord('r'):
                if len(self.drawing_points) > 0:
                    digit, confidence = self.recognize_digit()
                    self.recognized_digit = digit
                    self.confidence_level = confidence
                else:
                    print("Draw something first!")

        cap.release()
        cv2.destroyAllWindows()
        print("Application closed!")


if __name__ == "__main__":
    print("Handwritten Digit Recognition System (UPDATED)")
    print("Using Template Matching + Geometric Analysis + Rule-Based Classification (improved)")

    recognizer = HandwrittenDigitRecognizer()
    recognizer.run()

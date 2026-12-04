import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from sign_server import SignModel, app, model as loaded_model


class Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class FakeBox:
    cls = [Scalar(0)]
    xyxyn = np.array([[0.4, 0.4, 0.6, 0.6]])
    conf = [Scalar(0.9)]


class FakeDetections:
    boxes = [FakeBox()]
    names = {0: "hand"}


class FakeDetector:
    def predict(self, **kwargs):
        return [FakeDetections()]


class FakeScores:
    def numpy(self):
        return np.array([[0.01, 0.02, 0.02, 0.95]])


class FakeClassifier:
    def __call__(self, images, training=False):
        return FakeScores()


class SignModelPredictionTests(unittest.TestCase):
    def setUp(self):
        self.sign_model = SignModel.__new__(SignModel)
        self.sign_model.labels = ["a", "b", "c", "nothing"]

    def test_no_hand_class_is_returned_as_no_hand(self):
        prediction = self.sign_model._format_prediction(
            np.array([0.01, 0.02, 0.02, 0.95])
        )

        self.assertEqual(prediction["label"], "nothing")
        self.assertFalse(prediction["hand_detected"])

    def test_letter_prediction_remains_a_detected_hand(self):
        prediction = self.sign_model._format_prediction(
            np.array([0.9, 0.05, 0.03, 0.02])
        )

        self.assertEqual(prediction["label"], "a")
        self.assertTrue(prediction["hand_detected"])

    def test_no_hand_prediction_hides_false_detector_boxes(self):
        self.sign_model.tf = loaded_model.tf
        self.sign_model.np = np
        self.sign_model.image_size = (64, 64)
        self.sign_model.hand_detector = FakeDetector()
        self.sign_model.trained_model = FakeClassifier()
        self.sign_model.lock = threading.Lock()

        frame = io.BytesIO()
        Image.new("RGB", (640, 480), "white").save(frame, format="JPEG")

        prediction = self.sign_model.predict(frame.getvalue())

        self.assertEqual(prediction["label"], "nothing")
        self.assertFalse(prediction["hand_detected"])
        self.assertEqual(prediction["hands"], [])

    def test_no_hand_samples_can_be_collected(self):
        frame = io.BytesIO()
        Image.new("RGB", (160, 160), "gray").save(frame, format="JPEG")
        frame.seek(0)

        with tempfile.TemporaryDirectory() as directory:
            with patch("sign_server.WEBCAM_DATASET_DIR", Path(directory)):
                response = app.test_client().post(
                    "/api/collect",
                    data={
                        "label": "nothing",
                        "image": (frame, "background.jpg", "image/jpeg"),
                    },
                )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json["label"], "nothing")


if __name__ == "__main__":
    unittest.main()

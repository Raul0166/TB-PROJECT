from io import BytesIO
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from PIL import Image

from diagnosis.models import ChestImage
from diagnosis.services import PredictionOutcome


def _make_png_bytes(colored: bool = False, size=(512, 512)) -> bytes:
    rng = np.random.default_rng(12)
    if colored:
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        arr[:, :, 0] = 220
        arr[:, :, 1] = 40
        arr[:, :, 2] = 30
        img = Image.fromarray(arr, mode="RGB")
    else:
        y = np.linspace(0, 1, size[1])[:, None]
        x = np.linspace(0, 1, size[0])[None, :]
        base = 120 + 60 * np.sin(np.pi * x) * np.sin(np.pi * y)
        arr = np.clip(base + rng.normal(0, 18, (size[1], size[0])), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="L").convert("RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class DiagnosisWebTests(TestCase):
    def setUp(self):
        self._tmp_media = TemporaryDirectory()
        self._media_override = override_settings(MEDIA_ROOT=self._tmp_media.name)
        self._media_override.enable()
        self.user = User.objects.create_user(username="alice", password="StrongPassword123!")

    def tearDown(self):
        self._media_override.disable()
        self._tmp_media.cleanup()

    def test_home_loads(self):
        resp = self.client.get(reverse("home"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "decision-support screening prototype")

    def test_dashboard_requires_login(self):
        resp = self.client.get(reverse("dashboard"))
        self.assertEqual(resp.status_code, 302)

    def test_rejects_colored_non_xray_upload(self):
        self.client.force_login(self.user)
        bad_file = SimpleUploadedFile("ambulance.png", _make_png_bytes(colored=True), content_type="image/png")
        resp = self.client.post(reverse("upload_xray"), {"image": bad_file, "notes": "test"})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(ChestImage.objects.count(), 0)

    @patch("diagnosis.views.run_tb_screening")
    def test_valid_xray_creates_scan_and_redirects(self, mock_screen):
        mock_screen.return_value = PredictionOutcome(
            status="ACTIVE_TB_SUSPECTED",
            confidence=0.84,
            num_detections=1,
            detections=[{"class_id": 0, "class_name": "active_tb", "confidence": 0.84, "bbox_xyxy": [10, 20, 100, 120]}],
            recommendations=["Order GeneXpert MTB/RIF."],
            model_version="best.pt",
            annotated_png_bytes=None,
        )
        self.client.force_login(self.user)
        ok_file = SimpleUploadedFile("cxr.png", _make_png_bytes(colored=False), content_type="image/png")
        resp = self.client.post(reverse("upload_xray"), {"image": ok_file, "notes": "cough 3 weeks"})
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(ChestImage.objects.count(), 1)
        scan = ChestImage.objects.first()
        self.assertEqual(scan.diagnosis_result, "ACTIVE_TB_SUSPECTED")
        self.assertAlmostEqual(scan.confidence, 0.84)

    def test_user_cannot_view_other_users_scan(self):
        other = User.objects.create_user(username="bob", password="StrongPassword123!")
        scan = ChestImage.objects.create(
            user=other,
            image=SimpleUploadedFile("b.png", _make_png_bytes(), content_type="image/png"),
            diagnosis_result="NO_TB_DETECTED",
        )
        self.client.force_login(self.user)
        resp = self.client.get(reverse("scan_detail", args=[scan.pk]))
        self.assertEqual(resp.status_code, 404)

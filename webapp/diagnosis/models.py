from django.conf import settings
from django.db import models


class UserProfile(models.Model):
    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="profile",
    )
    middle_name = models.CharField(max_length=100, blank=True)
    facility = models.CharField(max_length=150, blank=True, help_text="Clinic or hospital name")
    profile_image = models.ImageField(upload_to="profile_images/", blank=True, null=True)

    def __str__(self) -> str:
        return f"Profile({self.user.username})"


class ChestImage(models.Model):
    class ResultChoices(models.TextChoices):
        ACTIVE_TB_SUSPECTED = "ACTIVE_TB_SUSPECTED", "Active TB Signs Detected"
        OBSOLETE_TB_SIGN = "OBSOLETE_TB_SIGN", "Obsolete/Old TB Signs Detected"
        NO_TB_DETECTED = "NO_TB_DETECTED", "No TB Signs Detected"
        MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE", "Model Not Yet Loaded"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="chest_images",
    )
    image = models.ImageField(upload_to="chest_images/")
    annotated_image = models.ImageField(upload_to="annotated_images/", blank=True, null=True)
    diagnosis_result = models.CharField(
        max_length=40,
        choices=ResultChoices.choices,
        default=ResultChoices.MODEL_UNAVAILABLE,
    )
    confidence = models.FloatField(default=0.0, help_text="Highest TB lesion confidence (0-1)")
    num_detections = models.PositiveIntegerField(default=0)
    detections_json = models.JSONField(default=list, blank=True)
    recommendations = models.JSONField(default=list, blank=True)
    model_version = models.CharField(max_length=100, blank=True)
    notes = models.TextField(blank=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-uploaded_at"]

    @property
    def confidence_percent(self) -> float:
        return round(self.confidence * 100.0, 1)

    @property
    def is_tb_flagged(self) -> bool:
        return self.diagnosis_result in {
            self.ResultChoices.ACTIVE_TB_SUSPECTED,
            self.ResultChoices.OBSOLETE_TB_SIGN,
        }

    def __str__(self) -> str:
        return f"ChestImage#{self.pk} ({self.diagnosis_result}, {self.confidence_percent}%)"

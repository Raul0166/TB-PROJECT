from django.contrib import admin

from .models import ChestImage, UserProfile


@admin.register(ChestImage)
class ChestImageAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "diagnosis_result", "confidence", "num_detections", "model_version", "uploaded_at")
    list_filter = ("diagnosis_result", "model_version", "uploaded_at")
    search_fields = ("user__username", "notes")
    readonly_fields = ("uploaded_at",)


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "facility", "middle_name")
    search_fields = ("user__username", "facility")

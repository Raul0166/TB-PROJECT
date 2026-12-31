from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User

from .models import ChestImage, UserProfile

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class RegisterForm(UserCreationForm):
    email = forms.EmailField(required=True)
    first_name = forms.CharField(max_length=100, required=True)
    last_name = forms.CharField(max_length=100, required=True)

    class Meta:
        model = User
        fields = ("username", "first_name", "last_name", "email", "password1", "password2")


class ChestImageUploadForm(forms.ModelForm):
    class Meta:
        model = ChestImage
        fields = ("image", "notes")
        widgets = {
            "notes": forms.Textarea(
                attrs={"rows": 2, "placeholder": "Optional clinical note (e.g., cough duration, view PA/AP)..."}
            ),
        }

    def clean_image(self):
        uploaded = self.cleaned_data.get("image")
        if not uploaded:
            raise forms.ValidationError("Please select a chest X-ray image to upload.")
        name = uploaded.name.lower()
        if not any(name.endswith(ext) for ext in ALLOWED_EXTENSIONS):
            raise forms.ValidationError(
                "Unsupported file format. Please upload PNG, JPG, JPEG, BMP, or TIFF."
            )
        if uploaded.size > 15 * 1024 * 1024:
            raise forms.ValidationError("Image file is too large (maximum 15 MB).")
        return uploaded


class UserProfileForm(forms.ModelForm):
    class Meta:
        model = UserProfile
        fields = ("middle_name", "facility", "profile_image")

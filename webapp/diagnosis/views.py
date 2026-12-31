from django.conf import settings
from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.shortcuts import get_object_or_404, redirect, render

from .forms import ChestImageUploadForm, RegisterForm, UserProfileForm
from .models import ChestImage, UserProfile
from .services import (
    MEDICAL_DISCLAIMER,
    run_tb_screening,
    save_annotated_image,
    validate_uploaded_xray,
)


def home(request):
    context = {
        "disclaimer": MEDICAL_DISCLAIMER,
        "model_ready": settings.TB_MODEL_PATH.exists(),
    }
    return render(request, "diagnosis/home.html", context)


def register(request):
    if request.user.is_authenticated:
        return redirect("dashboard")
    if request.method == "POST":
        form = RegisterForm(request.POST)
        if form.is_valid():
            user = form.save()
            UserProfile.objects.get_or_create(user=user)
            login(request, user)
            messages.success(request, "Account created successfully.")
            return redirect("dashboard")
    else:
        form = RegisterForm()
    return render(request, "registration/register.html", {"form": form})


@login_required
def dashboard(request):
    scans = ChestImage.objects.filter(user=request.user)[:20]
    total_scans = ChestImage.objects.filter(user=request.user).count()
    flagged_count = ChestImage.objects.filter(
        user=request.user,
        diagnosis_result__in=[
            ChestImage.ResultChoices.ACTIVE_TB_SUSPECTED,
            ChestImage.ResultChoices.OBSOLETE_TB_SIGN,
        ],
    ).count()
    return render(
        request,
        "diagnosis/dashboard.html",
        {
            "scans": scans,
            "total_scans": total_scans,
            "flagged_count": flagged_count,
            "model_ready": settings.TB_MODEL_PATH.exists(),
            "disclaimer": MEDICAL_DISCLAIMER,
        },
    )


@login_required
def upload_xray(request):
    if request.method == "POST":
        form = ChestImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            scan: ChestImage = form.save(commit=False)
            scan.user = request.user
            scan.save()

            # Step 1: Out-of-distribution / X-ray domain validation
            if settings.TB_OOD_CHECK_ENABLED:
                check = validate_uploaded_xray(scan.image.path)
                if not check.is_valid:
                    scan.image.delete(save=False)
                    scan.delete()
                    messages.error(request, check.message)
                    return render(
                        request,
                        "diagnosis/upload.html",
                        {"form": form, "disclaimer": MEDICAL_DISCLAIMER},
                        status=400,
                    )

            # Step 2: Run YOLO detection inference
            outcome = run_tb_screening(scan.image.path)
            scan.diagnosis_result = outcome.status
            scan.confidence = outcome.confidence
            scan.num_detections = outcome.num_detections
            scan.detections_json = outcome.detections
            scan.recommendations = outcome.recommendations
            scan.model_version = outcome.model_version
            scan.save()
            save_annotated_image(scan, outcome.annotated_png_bytes)

            return redirect("scan_detail", pk=scan.pk)
    else:
        form = ChestImageUploadForm()

    return render(
        request,
        "diagnosis/upload.html",
        {
            "form": form,
            "model_ready": settings.TB_MODEL_PATH.exists(),
            "disclaimer": MEDICAL_DISCLAIMER,
        },
    )


@login_required
def scan_detail(request, pk: int):
    scan = get_object_or_404(ChestImage, pk=pk, user=request.user)
    return render(
        request,
        "diagnosis/result_detail.html",
        {"scan": scan, "disclaimer": MEDICAL_DISCLAIMER},
    )


@login_required
def profile(request):
    user_profile, _ = UserProfile.objects.get_or_create(user=request.user)
    if request.method == "POST":
        form = UserProfileForm(request.POST, request.FILES, instance=user_profile)
        if form.is_valid():
            form.save()
            messages.success(request, "Profile updated.")
            return redirect("user_profile")
    else:
        form = UserProfileForm(instance=user_profile)
    return render(request, "diagnosis/profile.html", {"form": form, "profile": user_profile})

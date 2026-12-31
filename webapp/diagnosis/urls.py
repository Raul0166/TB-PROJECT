from django.urls import path

from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("register/", views.register, name="register"),
    path("dashboard/", views.dashboard, name="dashboard"),
    path("upload/", views.upload_xray, name="upload_xray"),
    path("scans/<int:pk>/", views.scan_detail, name="scan_detail"),
    path("profile/", views.profile, name="user_profile"),
]

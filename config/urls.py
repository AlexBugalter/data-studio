from django.contrib.auth.views import LoginView, LogoutView
from django.urls import path

from studio.api import endpoint
from studio.views import action, artifact, package, quality_file, workspace

urlpatterns = [
    path("login/", LoginView.as_view(template_name="login.html")),
    path("logout/", LogoutView.as_view()),
    path("", workspace),
    path("api/v1/projects/<int:project_id>/<path:path>", endpoint),
    path("versions/<int:pk>/<str:kind>/", package),
    path("quality/<int:pk>/", quality_file),
    path("action/", action),
    path("release/<int:pk>/", artifact),
]

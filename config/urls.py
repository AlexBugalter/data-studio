from django.contrib.auth.views import LoginView, LogoutView
from django.urls import path

from studio import (
    center,
    dialogue,
    hf_center,
    hub,
    math_center,
    preparation,
    python_lab,
    python_quality,
    python_review,
    python_verification,
    registry,
)
from studio.api import endpoint
from studio.training import laboratory
from studio.views import action, artifact, package, quality_file, workspace

urlpatterns = [
    path("python/verify/", python_verification.center),
    path("python/quality/", python_quality.center),
    path("python/review/", python_review.center),
    path("python/", python_lab.center),
    path("hf/", hf_center.center),
    path("math/", math_center.center),
    path("prep/", preparation.prep),
    path("models/", hub.hub),
    path("talk/", dialogue.talk),
    path("talk/<int:pk>/", dialogue.talk),
    path("local/", center.center),
    path("local/gguf/<int:pk>/", center.gguf),
    path("local/results/", center.results),
    path("training-lab/adapters/<int:pk>/", registry.artifact),
    path("training-lab/compare/", registry.compare),
    path("training-lab/", laboratory),
    path("login/", LoginView.as_view(template_name="login.html")),
    path("logout/", LogoutView.as_view()),
    path("", workspace),
    path("api/v1/projects/<int:project_id>/<path:path>", endpoint),
    path("versions/<int:pk>/<str:kind>/", package),
    path("quality/<int:pk>/", quality_file),
    path("action/", action),
    path("release/<int:pk>/", artifact),
]

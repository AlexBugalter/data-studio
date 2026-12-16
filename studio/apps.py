from django.apps import AppConfig
from django.core.checks import Error, Tags, register
from django.template import TemplateDoesNotExist, TemplateSyntaxError
from django.template.loader import get_template


class StudioConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "studio"


@register(Tags.templates)
def check_studio_templates(app_configs, **kwargs):
    errors = []
    for path in (
        "base.html",
        "login.html",
        "workspace.html",
        "dashboard.html",
        "stage2.css",
        "editor.js",
        "versions.html",
        "semantic.html",
        "split.html",
    ):
        try:
            get_template(path)
        except (TemplateDoesNotExist, TemplateSyntaxError) as exc:
            errors.append(Error(f"{path}: {exc}", id="studio.E001"))
    return errors

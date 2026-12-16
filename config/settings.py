import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PRIVATE = BASE_DIR / "private"
PRIVATE.mkdir(exist_ok=True)
key = PRIVATE / "django.key"
if not key.exists():
    key.write_text(secrets.token_hex(48))
SECRET_KEY = key.read_text().strip()
DEBUG = False
ALLOWED_HOSTS = ["localhost", "127.0.0.1"]
INSTALLED_APPS = [
    "django.contrib." + name
    for name in ("auth", "contenttypes", "sessions", "messages")
] + ["studio"]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
ROOT_URLCONF = "config.urls"
TEMPLATES = [
    dict(
        BACKEND="django.template.backends.django.DjangoTemplates",
        APP_DIRS=True,
        OPTIONS={
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ]
        },
    )
]
LOGIN_URL = "/login/"
LOGIN_REDIRECT_URL = "/"
LOGOUT_REDIRECT_URL = LOGIN_URL
LANGUAGE_CODE = "ru"
TIME_ZONE = "Europe/Kyiv"
USE_TZ = True
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
DATABASES = {
    "default": dict(
        ENGINE="django.db.backends.postgresql",
        NAME="postgres",
        USER="studio",
        HOST="127.0.0.1",
        PORT=55482,
        PASSWORD=(PRIVATE / "dbpass").read_text().strip(),
        OPTIONS={"connect_timeout": 4},
    )
}
DATA_UPLOAD_MAX_MEMORY_SIZE = 70 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 4000000
SESSION_COOKIE_NAME = "ds_session"
CSRF_COOKIE_NAME = "ds_csrf"
STATIC_URL = "/static/"
MEDIA_URL = "/media/"

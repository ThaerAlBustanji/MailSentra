from django.urls import path

from . import views

app_name = "emails"

urlpatterns = [
    path("", views.home, name="home"),
    path("analyze/", views.analyze, name="analyze"),
    path("results/", views.results, name="results"),
]

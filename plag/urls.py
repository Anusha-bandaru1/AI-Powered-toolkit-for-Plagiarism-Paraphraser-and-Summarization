from django.urls import path
from . import views

urlpatterns = [
    path('', views.home_page, name='homep'),
    path('welcome1/', views.welcome_page, name='welcome1'),
    path('paraphraser/', views.paraphraser, name='paraphraser'),
    path('summarizer/', views.summarizer_view, name='summarizer'),
    path('plagiarism/', views.plagiarism_checker_view, name='plagiarism_check'),
]
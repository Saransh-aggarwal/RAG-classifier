from django.urls import path
from . import views

urlpatterns = [
    path('', views.rag_home, name='rag_home'),
    path('upload/', views.upload_document, name='upload_document'),
    path('delete/<int:doc_id>/', views.delete_document, name='delete_document'),
]

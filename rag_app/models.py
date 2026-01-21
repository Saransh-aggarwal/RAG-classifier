from django.db import models
from django.contrib.auth.models import User

class UploadedDocument(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    file = models.FileField(upload_to='documents/')
    filename = models.CharField(max_length=255)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    
    # Classification Fields
    category = models.CharField(max_length=100, blank=True, null=True) # e.g. "Indian Tax", "Other"
    doc_type = models.CharField(max_length=100, blank=True, null=True) # e.g. "Invoice", "Return"
    is_rag_indexed = models.BooleanField(default=False)
    flag_reason = models.TextField(blank=True, null=True)

    def __str__(self):
        return self.filename

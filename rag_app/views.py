import json
from django.shortcuts import render
from django.http import JsonResponse
from django.contrib.auth.decorators import login_required
from .models import UploadedDocument
from .services import RAGService

@login_required
def rag_home(request):
    documents = UploadedDocument.objects.filter(user=request.user).order_by('-uploaded_at')
    return render(request, 'rag_app/index.html', {'documents': documents})

@login_required
def upload_document(request):
    if request.method == 'POST' and request.FILES.get('file'):
        file_obj = request.FILES['file']
        
        # 1. Create temporary object
        doc = UploadedDocument.objects.create(
            user=request.user,
            file=file_obj,
            filename=file_obj.name
        )
        
        try:
            service = RAGService()
            # 2. Process Document (Index -> Verify -> Delete)
            result = service.process_document(doc.file.path)
            
            # 3. Handle Errors
            if "error" in result:
                return JsonResponse({'status': 'error', 'message': result['error']})
            
            # 4. Update Model with Verification Results
            is_tax = result.get('is_tax_related', False)
            doc.is_rag_indexed = False # It is verified but not kept in index
            doc.category = "Indian Tax" if is_tax else "Other"
            doc.doc_type = result.get('document_type', 'Unknown')
            
            # Store details in flag_reason or meaningful field (or just ignore for now as requested)
            # We'll store a summary string
            details = result.get('verification_details', {})
            summary_str = f"Verification: {json.dumps(details)}"
            doc.flag_reason = summary_str if is_tax else result.get('summary', 'Not a tax document')
            
            doc.save()
                
            return JsonResponse({
                'status': 'success',
                'message': 'Document verified successfully.',
                'verification_result': result
            })
            
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': f'Processing error: {str(e)}'})

    return JsonResponse({'status': 'error', 'message': 'Invalid request.'})

@login_required
def delete_document(request, doc_id):
    if request.method == 'POST':
        from django.shortcuts import get_object_or_404
        doc = get_object_or_404(UploadedDocument, id=doc_id, user=request.user)
        
        # 1. Remove from RAG (Chroma/BM25)
        # Note: Proper deletion from Haystack stores requires ID mapping or file path mapping.
        # Ideally RAGService should handle this.
        try:
            service = RAGService()
            service.delete_document(doc.file.path)
        except Exception as e:
            print(f"RAG deletion error: {e}")
            
        # 2. Remove from DB and FileSystem
        if doc.file:
            doc.file.delete(save=False)
        doc.delete()
        
        return JsonResponse({'status': 'success', 'message': 'Document deleted.'})
    return JsonResponse({'status': 'error', 'message': 'Invalid method.'})

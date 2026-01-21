import json
from django import template
from django.utils.safestring import mark_safe

register = template.Library()

@register.filter(name='is_json')
def is_json(value):
    try:
        if not isinstance(value, str):
            return False
        if value.startswith("Verification:"):
             json.loads(value.replace("Verification: ", ""))
             return True
        return False
    except ValueError:
        return False

@register.filter(name='parse_verification')
def parse_verification(value):
    try:
        # Expected format: "Verification: {...}"
        if hasattr(value, 'startswith') and value.startswith("Verification:"):
            json_str = value.replace("Verification: ", "")
            data = json.loads(json_str)
            
            # Format as HTML
            html = '<div class="verification-grid" style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 8px;">'
            for k, v in data.items():
                key = k.replace('_', ' ').title()
                val = v if v else "N/A"
                html += f'<div style="background: rgba(255,255,255,0.05); padding: 4px 8px; border-radius: 4px;"><span style="color: #9ca3af; font-size: 0.75rem;">{key}</span><div style="font-weight: 500; font-size: 0.875rem;">{val}</div></div>'
            html += '</div>'
            return mark_safe(html)
        return value
    except Exception:
        return value

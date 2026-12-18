from django import forms

from .formats import Problem


class Settings(forms.Form):
    epochs = forms.IntegerField(min_value=1, max_value=1000)
    lr = forms.FloatField(min_value=1e-7, max_value=0.01)
    accumulation = forms.IntegerField(min_value=1, max_value=128)
    max_length = forms.IntegerField(min_value=64, max_value=8192)
    patience = forms.IntegerField(min_value=0, max_value=1000)
    min_delta = forms.FloatField(min_value=0, max_value=10)
    checkpoint_every = forms.IntegerField(min_value=1, max_value=1000)


def parameters(query):
    if not query:
        return None
    form = Settings(query)
    if not form.is_valid():
        raise Problem("Проверьте параметры обучения: " + ", ".join(form.errors))
    return form.cleaned_data

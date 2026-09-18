"""
URL configuration for btapp project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/6.0/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from predictor.views import home, predict, sample_predict, api_predict

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', home, name='home'),
    path('predict/', predict, name='predict'),
    path('sample/<str:sample_type>/', sample_predict, name='sample_predict'),
    path('api/predict/', api_predict, name='api_predict'),
]
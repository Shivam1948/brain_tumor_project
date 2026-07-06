# Brain Tumor Detection Project

Django web app for brain tumor prediction using a trained Keras model.

## Project structure

- `btapp/` - Django project and predictor app
- `btapp/predictor/brain_tumor_model.h5` - trained model used by the predictor
- `btapp/train_model.py` - model training script
- `scripts/` - helper scripts for local HBase setup

## Run locally

```powershell
cd btapp
python manage.py runserver
```

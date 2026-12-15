#!/bin/sh
exec gunicorn --bind=0.0.0.0:8000 --workers=1 --threads=4 --timeout=180 chat_backend:app

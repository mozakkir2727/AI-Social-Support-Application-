"""python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
Start Qdrant / Postgres / Mongo:

docker-compose up -d
Train the eligibility model (creates models/eligibility_model.joblib):

python train_model.py """

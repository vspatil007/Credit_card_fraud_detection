install:
	python -m pip install -r requirements.txt

train:
	python -m src.train --data data/creditcard.csv

api:
	uvicorn src.api:app --host 0.0.0.0 --port 8000

docker-up:
	docker compose up --build

docker-down:
	docker compose down

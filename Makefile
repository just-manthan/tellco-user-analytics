.PHONY: install test lint run demo dashboard mlflow docker docker-run figures slides report

install:      ## install the package with every extra
	pip install -e ".[all]"

test:         ## unit tests with coverage
	pytest

lint:
	ruff check src tests dashboard

run:          ## full analysis on the real extract
	tellco run --data data/raw/telcom_data.xlsx

demo:         ## full analysis on synthetic data
	tellco run --synthetic

figures:      ## static PNG charts for the slides / report
	python scripts/make_figures.py

dashboard:
	streamlit run dashboard/app.py

mlflow:
	mlflow ui --backend-store-uri sqlite:///artifacts/tracking/mlflow.db

docker:
	docker build -t tellco-user-analytics .

docker-run:
	docker run --rm -p 8501:8501 tellco-user-analytics

slides:       ## 20-slide findings deck from the artifacts
	python scripts/make_slides.py

report: run figures slides   ## everything for the submission

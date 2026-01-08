.PHONY: setup data train eval shap stability app all

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

data:
	python scripts/generate_mock_data.py

train:
	python -m src.train_model

eval:
	python -m src.evaluate_model

shap:
	python -m src.explain_model

stability:
	python -m src.stability

app:
	streamlit run app/app.py

all: data train shap stability eval

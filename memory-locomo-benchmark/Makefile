run-add:
	python run.py add --data_path dataset/locomo10.json --max_samples 2

run-search:
	python run.py search --data_path dataset/locomo10.json --output results.json

run-eval:
	python run.py eval --input results.json --output evals.json

run-score:
	python run.py score --input evals.json

run-clean:
	python run.py clean

run-all: run-add run-search run-eval run-score

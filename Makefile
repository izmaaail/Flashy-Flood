.PHONY: install flash fetch prepare train serve test demo seasonal clean help

help:
	@echo "Flash-Flood Early Warning System — SIH 2026 PS 26192"
	@echo ""
	@echo "  make install    install Python dependencies"
	@echo "  make flash      FULL PIPELINE: fetch -> features -> train  (needs internet, ~10 min)"
	@echo "  make serve      start the API + dashboard on http://localhost:8000"
	@echo "  make test       run the test suite"
	@echo "  make demo       one-line check that everything the judges will see works"
	@echo "  make seasonal   optional: the slower-moving monsoon context models"
	@echo "  make clean      delete generated data, models and outputs"

install:
	pip install -r requirements.txt

# --- the flash-flood system (the main deliverable) ------------------------
fetch:
	python src/fetch_hilly.py

prepare:
	python src/prepare_flash.py

train:
	python src/train_flash.py

flash: fetch prepare train

serve:
	cd src && uvicorn serve:app --reload --port 8000

test:
	pytest tests/ -v

demo:
	@echo "Checking the demo path end to end..."
	@python -c "import sys; sys.path.insert(0,'src'); import serve; \
print('API loads:', serve.health()); \
r = serve.score_site(sorted(serve.SITES)[0], mode='replay'); \
print('Scored', r['village'], '->', r['warning_level'], r['risk_score'])"
	@echo "OK. Now run: make serve   and open http://localhost:8000"

# --- optional seasonal context pipeline -----------------------------------
seasonal:
	python src/fetch_data.py
	python src/prepare_data.py
	python src/train_model.py
	python src/cluster_regimes.py

clean:
	rm -rf data/raw/hilly_hourly.csv.gz data/raw/site_terrain.csv \
	       data/raw/rainfall_india.csv data/processed/*.csv data/processed/*.gz \
	       data/iot/*.db models/*.joblib models/*.json \
	       outputs/*.png outputs/*.txt

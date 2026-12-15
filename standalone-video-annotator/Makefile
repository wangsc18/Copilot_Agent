.PHONY: setup run test check package package-with-data

setup:
	./setup.sh

run:
	./start.sh --open

test:
	.venv/bin/python -m unittest discover -s tests -v

check:
	.venv/bin/python -m compileall -q app tests scripts
	node --check app/static/app.js

package:
	.venv/bin/python scripts/package.py

package-with-data:
	.venv/bin/python scripts/package.py --with-data

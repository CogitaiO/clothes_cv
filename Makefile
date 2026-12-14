.PHONY: env-up env-build env-down env-cleanup cv-train cv-eval cv-shell cv-demo cv-test

env-up:
	@docker compose up -d

env-build:
	@docker compose up -d --build

env-down:
	@docker compose stop

env-cleanup:
	@docker compose down --remove-orphans

cv-train: env-up
	@docker compose exec cv python -m clothes_cv.train

cv-eval: env-up
	@docker compose exec cv python -m clothes_cv.evaluate

cv-shell: env-up
	@docker compose exec cv bash

cv-demo: env-up
	@docker compose exec cv python -m clothes_cv.predict /clothes_cv/input/$(IMAGE)

cv-test: env-up
	@docker compose exec cv python -m unittest discover -s tests -v

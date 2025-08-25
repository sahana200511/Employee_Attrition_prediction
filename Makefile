.PHONY: setup train eval api

setup:
\tpip install -r requirements.txt

train:
\tpython -m src.attrition.train

eval:
\tpython -m src.attrition.evaluate

api:
\tuvicorn src.attrition.api:app --reload

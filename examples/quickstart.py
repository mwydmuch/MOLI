"""Run after installing MOLI: python examples/quickstart.py."""

import numpy as np

from moli import BlockCoordinate, FrankWolfe, OMMA, SOLO, score

proba = np.array([[.8, .2, .6], [.1, .9, .4], [.7, .6, .2], [.2, .1, .9]])
y = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]])

pred = BlockCoordinate("macro_f1", k=1, random_state=0).predict(proba)
print("Batch macro F1:", score(y, pred))

rule = FrankWolfe("macro_f1", k=1, max_iter=5, random_state=0).fit(proba, y)
print("Calibration macro F1:", score(y, rule.predict(proba)))

for estimator in (OMMA("macro_f1", k=1), SOLO("micro_f1", k=1)):
    pred = estimator.predict_update(proba, y)
    print(type(estimator).__name__, "online macro F1:", score(y, pred))

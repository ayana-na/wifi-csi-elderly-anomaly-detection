import numpy as np
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from .config import N_CLASSES


def score(y, p):
    return dict(macro_f1=float(f1_score(y, p, average="macro", zero_division=0)),
                acc=float(accuracy_score(y, p)))


def per_class_f1(y, p):
    return f1_score(y, p, average=None, labels=list(range(N_CLASSES)), zero_division=0)


def cm(y, p):
    return confusion_matrix(y, p, labels=list(range(N_CLASSES)))

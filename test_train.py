from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from train import load_data, train_model


def _split():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def test_shape():
    X, y = load_data()
    assert X.shape == (10000, 5)


def test_no_missing_values():
    X, y = load_data()
    assert not X.isnull().any().any()
    assert not y.isnull().any()


def test_predictions_valid():
    X_tr, X_te, y_tr, y_te = _split()
    pred = train_model(X_tr, y_tr).predict(X_te)
    assert len(pred) == len(X_te)
    assert set(pred) <= {0, 1}


def test_f1_at_least_070():
    X_tr, X_te, y_tr, y_te = _split()
    pred = train_model(X_tr, y_tr).predict(X_te)
    assert f1_score(y_te, pred) >= 0.70

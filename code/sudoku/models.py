"""Train all six course classifiers on rendered digits plus training-photo crops."""
import time
import cv2 as cv
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from threadpoolctl import threadpool_limits
from .vision import normalize_digit

SEED = 4603


def synthetic_digits(per_digit=240, seed=SEED):
    """cv2.putText digits: six Hershey families, upright and italic, with condensed
    widths, stroke weights, rotation, shear, blur and noise for unseen printed fonts."""
    rng = np.random.default_rng(seed)
    fonts = [cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_PLAIN, cv.FONT_HERSHEY_DUPLEX,
             cv.FONT_HERSHEY_COMPLEX, cv.FONT_HERSHEY_TRIPLEX, cv.FONT_HERSHEY_COMPLEX_SMALL]
    images, labels = [], []
    for digit in range(1, 10):
        for i in range(per_digit):
            image = np.zeros((96,96), np.uint8)
            font = fonts[i % len(fonts)] | (cv.FONT_ITALIC if rng.random() < .2 else 0)
            scale = rng.uniform(1.6,2.6) * (1.6 if font & 15 == cv.FONT_HERSHEY_PLAIN else 1)
            # Wider strokes cover bold print while preserving light-weight examples.
            thickness = int(rng.integers(1, 7 if i % 3 else 12))
            (w,h), _ = cv.getTextSize(str(digit),font,scale,thickness)
            cv.putText(image,str(digit),((96-w)//2,(96+h)//2),font,scale,255,thickness,cv.LINE_AA)
            # Condensed / wide faces: scale x independently before rotation and shear.
            squeeze = rng.uniform(.55,1.15)
            affine = cv.getRotationMatrix2D((48,48),rng.uniform(-8,8),rng.uniform(.9,1.05))
            affine[0,:2] *= squeeze
            affine[0,2] += 48*(1-squeeze)
            affine[0,1] += rng.uniform(-.12,.12)
            image = cv.warpAffine(image,affine,(96,96))
            image = cv.GaussianBlur(image,(3,3),float(rng.uniform(.1,1.2)))
            image = np.clip(image.astype(float)+rng.normal(0,10,image.shape),0,255).astype(np.uint8)
            _, mask = cv.threshold(image,70,255,cv.THRESH_BINARY)
            images.append(normalize_digit(mask))
            labels.append(digit)
    return np.array(images), np.array(labels)


def features(images):
    return np.asarray(images,dtype=np.float32).reshape(-1,784)/255


def train_comparison(train_images, train_labels, validation_images, validation_labels):
    x, y = features(train_images), np.asarray(train_labels)
    xv = features(validation_images)
    # Independent synthetic validation set, with a seed never used for training.
    # Break saturated real-validation ties without inspecting the photo test set.
    synthetic_val, synthetic_labels = synthetic_digits(80, seed=SEED+1)
    xsv = features(synthetic_val)
    models, rows = {}, []
    for pca in (False,True):
        for kind in ('knn','svm','mlp'):
            classifier = {'knn': lambda: KNeighborsClassifier(n_neighbors=3,weights='distance'),
                          'svm': lambda: SVC(C=8,gamma='scale'),
                          'mlp': lambda: MLPClassifier(hidden_layer_sizes=(64,),max_iter=150,
                                early_stopping=True,random_state=SEED)}[kind]()
            steps = [('scale',StandardScaler())]
            if pca:
                steps.append(('pca',PCA(n_components=min(48,len(y)-1),random_state=SEED)))
            steps.append(('classifier',classifier))
            model = Pipeline(steps)
            start = time.perf_counter()
            with threadpool_limits(limits=2):
                model.fit(x,y)
                predicted = model.predict(xv)
                synthetic_predicted = model.predict(xsv)
            name = kind + ('_pca' if pca else '_pixels')
            models[name] = model
            rows.append({'model':name,'validation_accuracy':float(accuracy_score(validation_labels,predicted)),
                         'synthetic_validation_accuracy':float(accuracy_score(synthetic_labels, synthetic_predicted)),
                         'fit_predict_seconds':round(time.perf_counter()-start,3)})
            print(rows[-1],flush=True)
    selected = max(rows,key=lambda r:(r['validation_accuracy'],r['synthetic_validation_accuracy']))['model']
    return models, rows, selected


def evaluate_classifiers(models, images, labels):
    x = features(images)
    rows = []
    with threadpool_limits(limits=2):
        for name, model in models.items():
            start = time.perf_counter()
            predicted = model.predict(x)
            rows.append({'model':name,'test_accuracy':float(accuracy_score(labels,predicted)),
                         'test_samples':len(labels),'predict_seconds':time.perf_counter()-start,
                         'confusion_matrix':confusion_matrix(labels,predicted,labels=list(range(1,10))).tolist()})
    return rows


def refine_closed_loops(images, predictions):
    """Resolve likely 6/9-to-8 errors with stable interior-hole evidence.

    The classifier still handles every digit. A predicted 8 changes only if a
    substantial single counter stays in the same half across two thresholds.
    """
    refined = np.array(predictions).copy()
    for i in np.flatnonzero(refined == 8):
        mask = images[i]
        locations = []
        for threshold in (80, 144):
            ink = (mask > threshold).astype(np.uint8)
            rows = np.flatnonzero(ink.any(axis=1))
            if len(rows) < 5:
                break
            count, labels, stats, centers = cv.connectedComponentsWithStats(1-ink, connectivity=4)
            holes = [j for j in range(1, count) if j != labels[0,0]]
            if len(holes) != 1 or stats[holes[0], cv.CC_STAT_AREA] < 5:
                break
            locations.append((centers[holes[0],1] - rows[0]) / (rows[-1] - rows[0] + 1))
        if len(locations) == 2 and max(locations) < .43:
            refined[i] = 9
        elif len(locations) == 2 and min(locations) > .57:
            refined[i] = 6
    return refined


def recognize(model, result):
    board = np.zeros((9,9),int)
    occupied = result['occupied']
    if occupied.any():
        digits = result['digits'][occupied.ravel()]
        with threadpool_limits(limits=2):
            classified = model.predict(features(digits))
        board[occupied] = refine_closed_loops(digits, classified)
    return board


def pca_sweep(train_images, train_labels, validation_images, validation_labels,
              components=(4, 8, 16, 24, 32, 48, 64, 96, 128)):
    """Validation accuracy against PCA dimension, plus cumulative explained variance."""
    x, xv = features(train_images), features(validation_images)
    scaler = StandardScaler().fit(x)
    xs, xvs = scaler.transform(x), scaler.transform(xv)
    full = PCA(n_components=max(components), random_state=SEED).fit(xs)
    variance = np.cumsum(full.explained_variance_ratio_)
    rows = []
    with threadpool_limits(limits=2):
        for k in components:
            z, zv = full.transform(xs)[:, :k], full.transform(xvs)[:, :k]
            row = {'components': k, 'explained_variance': float(variance[k-1])}
            for kind, model in (('knn', KNeighborsClassifier(n_neighbors=3, weights='distance')),
                                ('svm', SVC(C=8, gamma='scale')),
                                ('mlp', MLPClassifier(hidden_layer_sizes=(64,), max_iter=150,
                                                      early_stopping=True, random_state=SEED))):
                row[kind] = float(accuracy_score(validation_labels, model.fit(z, train_labels).predict(zv)))
            rows.append(row)
    return rows

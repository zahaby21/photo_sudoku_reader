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


def synthetic_digits(per_digit=180, seed=SEED):
    rng = np.random.default_rng(seed)
    fonts = [cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_PLAIN, cv.FONT_HERSHEY_DUPLEX,
             cv.FONT_HERSHEY_COMPLEX, cv.FONT_HERSHEY_TRIPLEX, cv.FONT_HERSHEY_COMPLEX_SMALL]
    images, labels = [], []
    for digit in range(1, 10):
        for i in range(per_digit):
            image = np.zeros((64,64), np.uint8)
            font = fonts[i % len(fonts)]
            scale = rng.uniform(1.1,1.9) * (1.6 if font == cv.FONT_HERSHEY_PLAIN else 1)
            thickness = int(rng.integers(1,4))
            (w,h), _ = cv.getTextSize(str(digit),font,scale,thickness)
            cv.putText(image,str(digit),((64-w)//2,(64+h)//2),font,scale,255,thickness,cv.LINE_AA)
            affine = cv.getRotationMatrix2D((32,32),rng.uniform(-9,9),rng.uniform(.9,1.05))
            affine[0,1] += rng.uniform(-.1,.1)
            image = cv.warpAffine(image,affine,(64,64))
            image = cv.GaussianBlur(image,(3,3),float(rng.uniform(.1,.9)))
            image = np.clip(image.astype(float)+rng.normal(0,8,image.shape),0,255).astype(np.uint8)
            _, mask = cv.threshold(image,70,255,cv.THRESH_BINARY)
            images.append(normalize_digit(mask))
            labels.append(digit)
    return np.array(images), np.array(labels)


def features(images):
    return np.asarray(images,dtype=np.float32).reshape(-1,784)/255


def train_comparison(train_images, train_labels, validation_images, validation_labels):
    x, y = features(train_images), np.asarray(train_labels)
    xv = features(validation_images)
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
            name = kind + ('_pca' if pca else '_pixels')
            models[name] = model
            rows.append({'model':name,'validation_accuracy':float(accuracy_score(validation_labels,predicted)),
                         'fit_predict_seconds':round(time.perf_counter()-start,3)})
            print(rows[-1],flush=True)
    selected = max(rows,key=lambda r:r['validation_accuracy'])['model']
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


def recognize(model, result):
    board = np.zeros((9,9),int)
    occupied = result['occupied']
    if occupied.any():
        with threadpool_limits(limits=2):
            board[occupied] = model.predict(features(result['digits'][occupied.ravel()]))
    return board

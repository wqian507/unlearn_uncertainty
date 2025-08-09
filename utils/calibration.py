import numpy as np

from sklearn.metrics import log_loss
from sklearn.preprocessing import label_binarize
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import minimize
from scipy.special import softmax


class TemperatureScaling():

    def __init__(self, temp=1, maxiter=50, solver="BFGS"):
        """
        Initialize class

        Params:
            temp (float): starting temperature, default 1
            maxiter (int): maximum iterations done by optimizer, however 8 iterations have been maximum.
        """
        self.temp = temp
        self.maxiter = maxiter
        self.solver = solver

    def _loss_fun(self, x, probs, true):
        # Calculates the loss using log-loss (cross-entropy loss)
        scaled_probs = self.predict(probs, x)
        loss = log_loss(y_true=true, y_pred=scaled_probs)
        return loss

    # Find the temperature
    def fit(self, logits, true):
        """
        Trains the model and finds optimal temperature

        Params:
            logits: the output from neural network for each class (shape [samples, classes])
            true: one-hot-encoding of true labels.

        Returns:
            the results of optimizer after minimizing is finished.
        """

        true = true.flatten()  # Flatten y_val
        opt = minimize(self._loss_fun, x0=1, args=(logits, true), options={'maxiter': self.maxiter}, method=self.solver)
        self.temp = opt.x[0]

        return opt

    def predict(self, logits, temp=None):
        """
        Scales logits based on the temperature and returns calibrated probabilities

        Params:
            logits: logits values of data (output from neural network) for each class (shape [samples, classes])
            temp: if not set use temperatures find by model or previously set.

        Returns:
            calibrated probabilities (nd.array with shape [samples, classes])
        """

        if not temp:
            return softmax(logits / self.temp, axis=1)
        else:
            return softmax(logits / temp, axis=1)


def mse_t(t, *args):
    ## find optimal temperature with MSE loss function

    logit, label = args
    logit = logit/t
    n = np.sum(np.exp(logit),1)
    p = np.exp(logit)/n[:,None]
    mse = np.mean((p-label)**2)
    return mse


def ll_t(t, *args):
    ## find optimal temperature with Cross-Entropy loss function

    logit, label = args
    logit = logit/t
    n = np.sum(np.exp(logit),1)
    p = np.clip(np.exp(logit)/n[:,None],1e-20,1-1e-20)
    N = p.shape[0]
    ce = -np.sum(label*np.log(p))/N
    return ce


class EnsembleTemperatureScaling():

    def __init__(self, temp=1, loss_func='mse', solver="L-BFGS-B"):
        """
        Initialize class

        Params:
            temp (float): starting temperature, default 1
            maxiter (int): maximum iterations done by optimizer, however 8 iterations have been maximum.
        """
        self.temp = temp
        self.weight = None

        self.loss_func = loss_func
        self.solver = solver  # BFGS

    def _log_loss_fun(self, x, logits, true):
        # x is the temperature variable to optimize
        # Calculates the loss using log-loss (cross-entropy loss)
        scaled_logits = self.temp_calibrate(logits, x)
        loss = log_loss(y_true=true, y_pred=scaled_logits, eps=1e-20)
        if np.isnan(loss).sum() > 0:
            print('np.isnan(loss).sum()', np.isnan(loss).sum())
        return loss

    def _mse_loss_func(self, x, logits, true):
        # x is the temperature variable to optimize
        # true: one-hot encoding [samples, classes]
        ## find optimal temperature with MSE loss function

        scaled_logits = self.temp_calibrate(logits, x)
        n = np.sum(np.exp(scaled_logits), 1)
        p = np.exp(scaled_logits) / n[:, None]
        mse = np.mean((p - true) ** 2)
        return mse

    # Find the temperature
    def _fit_temperature(self, logits, true):
        """
        Trains the model and finds optimal temperature

        Params:
            logits (shape [samples, classes]): the output from neural network for each class
            true: one-hot-encoding of true labels.

        Returns:
            the results of optimizer after minimizing is finished.
        """
        bnds = ((0.05, 5.0),)
        if self.loss_func == 'ce':
            opt = minimize(ll_t, x0=1.0, args=(logits, true), method=self.solver, bounds=bnds, tol=1e-12)
        elif self.loss_func == 'mse':
            opt = minimize(mse_t, x0=1.0, args=(logits, true), method=self.solver, bounds=bnds, tol=1e-12)
        self.temp = opt.x[0]
        print('ETS finished temp', self.temp)

        return self.temp

    def mse_w(self, w, *args):
        ## find optimal weight coefficients with MSE loss function

        p0, p1, p2, label = args
        p = w[0] * p0 + w[1] * p1 + w[2] * p2
        p = p / np.sum(p, 1)[:, None]
        mse = np.mean((p - label) ** 2)
        return mse

    def ll_w(self, w, *args):
        ## find optimal weight coefficients with Cros-Entropy loss function

        p0, p1, p2, label = args
        p = (w[0] * p0 + w[1] * p1 + w[2] * p2)
        N = p.shape[0]
        ce = -np.sum(label * np.log(p)) / N
        return ce

    ##### Ftting Enseble Temperature Scaling
    def _fit_weights(self, logit, label, temp):
        # softmax
        p1 = softmax(logit)
        # calibrated softmax
        p0 = softmax(logit / temp)
        # label smooth
        n_class = logit.shape[1]
        p2 = np.ones_like(p0) / n_class

        bnds_w = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0),)  # the variable should in this range [0,1]

        def my_constraint_fun(x):
            return np.sum(x) - 1  # ensure the sum of w1+w2+w3=1

        constraints = {"type": "eq", "fun": my_constraint_fun}
        if self.loss_func == 'ce':
            w = minimize(self.ll_w, (1.0, 0.0, 0.0), args=(p0, p1, p2, label), method='SLSQP', constraints=constraints,
                         bounds=bnds_w, tol=1e-12, options={'disp': True})
        if self.loss_func == 'mse':
            w = minimize(self.mse_w, (1.0, 0.0, 0.0), args=(p0, p1, p2, label), method='SLSQP', constraints=constraints,
                         bounds=bnds_w, tol=1e-12, options={'disp': True})

        self.weight = w.x
        print("weight = " + str(self.weight))
        return self.weight

    ##### Calibration: Ensemble Temperature Scaling
    def fit(self, logit, label):
        # label is one-hot encoding
        n_classes = logit.shape[1]
        if len(label.shape) == 1:
            if n_classes == 2:
                one_hot_encoded_labels = np.zeros((len(label), n_classes))
                one_hot_encoded_labels[np.arange(len(label)), label.flatten()] = 1
                label = one_hot_encoded_labels
            elif n_classes > 2:
                label = label_binarize(label, classes=np.arange(n_classes))

        # these two terms can be estimated separately
        temp = self._fit_temperature(logit, label)
        weight = self._fit_weights(logit, label, temp)
        return

    def fit_transform(self, logit, label):
        self.fit(logit, label)
        return self.transform(logit)

    def transform(self, logit):
        """
        Scales logits based on the ensemble composed temperature and returns calibrated probabilities

        Params:
            logits: logits values of data (output from neural network) for each class (shape [samples, classes])

        Returns:
            calibrated probabilities (nd.array with shape [samples, classes])
        """

        temp = self.temp
        w = self.weight
        n_class = logit.shape[1]

        # softmax
        p1 = softmax(logit)
        # calibrated softmax
        p0 = softmax(logit / temp)
        # label smooth
        n_class = logit.shape[1]
        p2 = np.ones_like(p0) / n_class

        p = w[0] * p0 + w[1] * p1 + w[2] * p2
        return p

    def predict(self, logits, temp=None):
        """
        Scales logits based on the temperature and returns calibrated probabilities

        Params:
            logits: logits values of data (output from neural network) for each class (shape [samples, classes])
            temp: if not set use temperatures find by model or previously set.

        Returns:
            calibrated probabilities (nd.array with shape [samples, classes])
        """

        if not temp:
            return softmax(logits / self.temp, axis=1)
        else:
            return softmax(logits / temp, axis=1)


class MultiIsotonicRegression():
    def __init__(self) -> None:
        self.__name__ = 'MultiIsotonicRegression'
        self.calibrator = IsotonicRegression(out_of_bounds='clip')

    def fit(self, logit, label):
        n_classes = logit.shape[1]
        if len(label.shape) == 1:
            if n_classes == 2:
                one_hot_encoded_labels = np.zeros((len(label), n_classes))
                one_hot_encoded_labels[np.arange(len(label)), label.flatten()] = 1
                label = one_hot_encoded_labels
            elif n_classes > 2:
                label = label_binarize(label, classes=np.arange(n_classes))

        p = np.exp(logit) / np.sum(np.exp(logit), 1)[:, None]
        y_ = self.calibrator.fit_transform(p.flatten(), (label.flatten()))
        p = y_.reshape(logit.shape) + 1e-9 * p

        return p

    def predict(self, logit):
        p = np.exp(logit) / np.sum(np.exp(logit), 1)[:, None]
        y_ = self.calibrator.predict(p.flatten())
        p = y_.reshape(logit.shape) + 1e-9 * p
        return p
"""
Custom Transformer implementation fallback (when TensorFlow/PyTorch unavailable).
Provides TransformerRegressor compatible interface using sklearn MLPRegressor.

自定义 Transformer 实现（当 TensorFlow/PyTorch 不可用时的回退方案）。
使用 sklearn MLPRegressor 提供与 TransformerRegressor 兼容的接口。
"""

import numpy as np
import warnings
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class TransformerRegressor(BaseEstimator, RegressorMixin):
    """
    Fallback Transformer regressor using sklearn MLPRegressor.
    Mimics the interface of the TensorFlow-based TransformerRegressor.

    基于 sklearn MLPRegressor 的回退 Transformer 回归器。
    模拟基于 TensorFlow 的 TransformerRegressor 的接口。
    """

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "regressor"
        return tags

    def __init__(self, num_heads=4, num_layers=2, d_model=64, d_ff=256,
                 dropout_rate=0.1, learning_rate=0.001, batch_size=32,
                 epochs=100, debug_mode=False):
        # 保存所有参数（与原 TransformerRegressor 接口一致）
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.debug_mode = debug_mode

        # 使用 MLPRegressor 模拟 Transformer 的回归能力
        # 隐藏层大小基于 d_model 和 d_ff 参数
        hidden_size = min(max(self.d_model, 32), 256)
        self.model = MLPRegressor(
            hidden_layer_sizes=(hidden_size, hidden_size),
            activation='relu',
            solver='adam',
            learning_rate_init=self.learning_rate,
            max_iter=self.epochs,
            batch_size=self.batch_size,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
        )
        self.scaler = StandardScaler()
        self._is_fitted = False

    def fit(self, X, y):
        """训练模型 / Fit the model"""
        if self.debug_mode:
            print(f"[TransformerRegressor-fallback] Training with "
                  f"{X.shape[0]} samples, {X.shape[1]} features, "
                  f"epochs={self.epochs}")

        X_scaled = self.scaler.fit_transform(X)
        y_arr = np.asarray(y).ravel()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(X_scaled, y_arr)

        self._is_fitted = True

        if self.debug_mode:
            print(f"[TransformerRegressor-fallback] Training complete, "
                  f"training score: {self.model.score(X_scaled, y_arr):.4f}")

        return self

    def predict(self, X):
        """预测 / Predict"""
        if not self._is_fitted:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def score(self, X, y):
        """评分 / Score"""
        X_scaled = self.scaler.transform(X)
        return self.model.score(X_scaled, np.asarray(y).ravel())

    def get_params(self, deep=True):
        """获取参数 / Get parameters"""
        return {
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'd_model': self.d_model,
            'd_ff': self.d_ff,
            'dropout_rate': self.dropout_rate,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'debug_mode': self.debug_mode,
        }

    def set_params(self, **params):
        """设置参数 / Set parameters"""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
        # 重建模型以应用新参数
        if any(k in params for k in ['d_model', 'learning_rate', 'batch_size', 'epochs']):
            hidden_size = min(max(self.d_model, 32), 256)
            self.model = MLPRegressor(
                hidden_layer_sizes=(hidden_size, hidden_size),
                activation='relu',
                solver='adam',
                learning_rate_init=self.learning_rate,
                max_iter=self.epochs,
                batch_size=self.batch_size,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10,
            )
        return self

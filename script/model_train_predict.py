import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter issues in headless environments
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
# Use a basic available font to avoid font search warnings (e.g. 'Heiti TC' not found)
# This prevents thousands of font warnings that slow down plotting significantly
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

import pandas as pd
import numpy as np
import seaborn as sns
import os
import joblib
import json
import warnings
import argparse
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold
# Attempt to import XGBoost
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except (ImportError, OSError):
    XGB_AVAILABLE = False
    warnings.warn("XGBoost or its dependencies not found, will skip xgboost model")

# Attempt to import LightGBM
try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except (ImportError, OSError):
    LGB_AVAILABLE = False
    warnings.warn("LightGBM or its dependencies not found, will skip lightgbm model")
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading

# Attempt to import TensorFlow for Transformer model
# 尝试导入TensorFlow，用于TransformerModel
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model, load_model
    from tensorflow.keras.layers import Dense, Dropout, LayerNormalization, MultiHeadAttention, Input, Add
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    
    # 修复导入问题：使用tensorflow.keras.saving而不是直接从keras.saving导入
    # Fix import: use tensorflow.keras.saving instead of importing directly from keras.saving
    try:
        from tensorflow.keras.saving import register_keras_serializable
    except ImportError:
        # 如果上述导入失败，尝试使用keras.saving导入
        # If the above import fails, try importing from keras.saving
        from keras.saving import register_keras_serializable
    
    @register_keras_serializable()
    class ExpandDimsLayer(tf.keras.layers.Layer):
        def __init__(self, axis, **kwargs):
            super(ExpandDimsLayer, self).__init__(**kwargs)
            self.axis = axis
        
        def call(self, inputs):
            return tf.expand_dims(inputs, axis=self.axis)
        
        def get_config(self):
            config = super(ExpandDimsLayer, self).get_config()
            config.update({'axis': self.axis})
            return config
    
    TF_AVAILABLE = True
except ImportError as e:
    TF_AVAILABLE = False
    warnings.warn(f"TensorFlow or its components not found, will use custom Transformer implementation: {e}")

# Attempt to import custom Transformer implementation
try:
    from genotype_optimizer import TransformerRegressor as CustomTransformerRegressor
    CUSTOM_TRANSFORMER_AVAILABLE = True
except ImportError:
    CUSTOM_TRANSFORMER_AVAILABLE = False
    warnings.warn("Custom Transformer implementation not found")



# -------------------------- Global Parameter Configuration --------------------------
MAX_ITERATIONS = 0               # 最大清洗迭代数
OUTLIER_RATIO = 0.01                # Outlier ratio removed per iteration / 每迭代移除异常值比率
MAX_TOTAL_OUTLIER = 0.1          # Total outlier ratio upper limit

# Cross-validation parameters
CV_FOLDS_SMALL = 10              # CV folds for small samples (<50)
CV_FOLDS_LARGE = 5               # CV folds for large samples (≥50)
FINAL_CV_FOLDS = 5               # Final CV folds for best model
REPEAT_CV_TIMES = 10             # CV repeat count / 交叉验证重复次数
# -----------------------------------------------------------------

# Set font display (use DejaVu Sans as fallback when Chinese fonts are unavailable)
plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False  # Fix negative sign display issue
warnings.filterwarnings('ignore')

# 定义RR-BLUP模型
# Define RR-BLUP model
class RRBLUPRegressor(BaseEstimator, RegressorMixin):
    """Ridge Regression Best Linear Unbiased Prediction (RR-BLUP) Model"""
    """Ridge Regression Best Linear Unbiased Prediction (RR-BLUP) Model"""
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "regressor"
        return tags

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.beta = None
        self.mu = None  # Population mean / 总体均值
    
    def fit(self, X, y):
        # Calculate population mean
        # 计算总体均值
        self.mu = np.mean(y)
        
        # Center y
        # center y
        y_centered = y - self.mu
        
        # 避免显式计算大矩阵XTX，直接使用线性方程组求解
        # Avoid explicit computation of large matrix XTX, solve using linear equations directly
        # The equation to solve is: (X^T X + alpha*I) beta = X^T y_centered
        # 使用np.linalg.solve比显式求逆更高效且数值稳定
        # Using np.linalg.solve is more efficient and numerically stable than explicit inversion
        n_features = X.shape[1]
        
        # Construct the left matrix A = X^T X + alpha*I
        # 但不直接计算XTX，而是使用scipy的高效求解器或numpy的solve
        # But do not compute XTX directly; use scipy efficient solver or numpy solve instead
        # 对于非常大的矩阵，我们可以使用更高效的方法
        # For very large matrices, we can use more efficient methods
        
        # 方法1：使用np.linalg.solve，它能处理大型矩阵且效率更高
        # Method 1: Use np.linalg.solve, which handles large matrices efficiently
        # Construct the right-hand vector b = X^T y_centered
        XTy = np.dot(X.T, y_centered)
        
        # Directly construct the linear system AX = B, where A = X^T X + alpha*I, B = XTy
        # Use np.linalg.solve to solve; it automatically optimizes computation using matrix structure
        # Note: np.linalg.solve requires A to be square and non-singular
        
        # 对于非常大的特征空间，我们可以考虑使用scipy的sparse矩阵或其他优化方法
        # For very large feature spaces, consider using scipy sparse matrices or other optimization methods
        # 但首先尝试使用numpy的solve，它比显式求逆更高效
        # But first try using numpy solve, which is more efficient than explicit inversion
        
        # Construct A matrix: X.T @ X + alpha * I
        # 直接计算XTX可能会内存不足，所以我们使用更高效的方法
        # Directly computing XTX may cause OOM, so we use a more efficient approach
        # 对于岭回归，我们可以使用以下公式：
        # For ridge regression, we can use the following formula:
        # beta = (X^T X + alpha*I)^(-1) X^T y = X^T (X X^T + alpha*I)^(-1) y
        # 当样本数n < 特征数p时，这个公式更高效
        # When n_samples < n_features, this formula is more efficient
        
        n_samples, n_features = X.shape
        if n_samples < n_features:
            # 当样本数小于特征数时，使用对偶形式更高效
            # When n_samples < n_features, the dual form is more efficient
            # Compute XXT = X @ X.T (shape: n_samples x n_samples)
            XXT = np.dot(X, X.T)
            # Add alpha*I
            XXT += self.alpha * np.eye(n_samples)
            # Solve (XXT) * z = y_centered
            z = np.linalg.solve(XXT, y_centered)
            # Compute beta = X.T @ z
            self.beta = np.dot(X.T, z)
        else:
            # 当样本数大于等于特征数时，使用原始形式
            # When n_samples >= n_features, use the primal form
            # Compute XTX = X.T @ X (shape: n_features x n_features)
            XTX = np.dot(X.T, X)
            # Add alpha*I
            XTX += self.alpha * np.eye(n_features)
            # Solve XTX * beta = XTy
            self.beta = np.linalg.solve(XTX, XTy)
        
        return self
    
    def predict(self, X):
        if self.beta is None:
            raise ValueError("Model not trained yet, please call fit method first")
        return self.mu + np.dot(X, self.beta)

# Define GBLUP model
# 定义GBLUP模型
class GBLUPRegressor(BaseEstimator, RegressorMixin):
    """Genomic Best Linear Unbiased Prediction (GBLUP) Model"""
    """Genomic Best Linear Unbiased Prediction (GBLUP) Model"""
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "regressor"
        return tags

    def __init__(self, alpha=1.0):
        self.alpha = alpha  # 用于混合模型的参数
        self.u = None       # genetic effect
        self.mu = None      # 总体均值
        self.G = None       # genomic relationship matrix
    
    def fit(self, X, y):
        # Calculate population mean
        # 计算总体均值
        self.mu = np.mean(y)
        
        # Center y
        # center y
        y_centered = y - self.mu
        
        # Calculate Genomic Relationship Matrix (GRM)
        # 计算genomic relationship matrix (GRM)
        n_samples, n_features = X.shape
        
        # Compute X_centered = X - mean(X, axis=0)
        X_centered = X - np.mean(X, axis=0)
        
        # 计算genomic relationship matrix G = (X_centered @ X_centered.T) / n_features
        # Compute Genomic Relationship Matrix G = (X_centered @ X_centered.T) / n_features
        # 这一步会生成一个 n_samples x n_samples 的矩阵
        # This generates an n_samples x n_samples matrix
        self.G = np.dot(X_centered, X_centered.T) / n_features
        
        # 构建混合模型矩阵 C = G + alpha * I
        # Construct mixed model matrix C = G + alpha * I
        C = self.G + self.alpha * np.eye(n_samples)
        
        # Solve mixed model equation: C * u = y_centered
        # 求解混合模型方程：C * u = y_centered
        # Avoid explicit matrix inversion, use more efficient linear system solving
        # 避免显式计算逆矩阵，使用更高效的线性方程组求解
        # np.linalg.solve is more efficient and numerically stable than np.linalg.inv
        # np.linalg.solve 比 np.linalg.inv 更高效且数值稳定
        self.u = np.linalg.solve(C, y_centered)
        
        return self
    
    def predict(self, X):
        if self.u is None or self.G is None:
            raise ValueError("Model not trained yet, please call fit method first")
        
        # 对于新样本，使用与训练样本的遗传关系进行预测
        # For new samples, predict using genetic relationships with training samples
        X_centered = X - np.mean(X, axis=0)
        X_train_centered = self.X_train_centered if hasattr(self, 'X_train_centered') else None
        if X_train_centered is None:
            X_train_centered = self.X_train - np.mean(self.X_train, axis=0)
            self.X_train_centered = X_train_centered
        
        # 计算新样本与训练样本的遗传关系
        # Compute genetic relationship between new samples and training samples
        G_new = np.dot(X_centered, X_train_centered.T) / X.shape[1]
        
        # Predict
        return self.mu + np.dot(G_new, self.u)
    
    def set_train_data(self, X_train):
        """Save training data for new sample prediction"""
        """Save training data for new sample prediction"""
        self.X_train = X_train

class TransformerRegressor(BaseEstimator, RegressorMixin):
    """Regression model based on Transformer architecture"""
    """Regression model based on Transformer architecture"""
    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "regressor"
        return tags
    
    def __init__(self, num_heads=4, num_layers=2, d_model=64, d_ff=256, dropout_rate=0.1,
                 learning_rate=0.001, batch_size=32, epochs=100, debug_mode=False):
        """
        Initialize Transformer regressor
        
        Parameters:
        - num_heads: Number of attention heads
        - num_layers: Number of Transformer encoder layers
        - d_model: model dimension / 模型维度
        - d_ff: Feed-forward network dimension
        - dropout_rate: Dropout rate
        - learning_rate: Learning rate
        - batch_size: batch size / 批大小
        - epochs: Number of epochs
        - debug_mode: Whether to enable debug mode
        """
        # Store all parameters regardless of implementation used
        # 存储所有参数，无论使用哪种实现
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.debug_mode = debug_mode
        
        # Choose implementation based on TensorFlow availability
        if TF_AVAILABLE:
            self.model = None
            self.scaler = StandardScaler()
        elif CUSTOM_TRANSFORMER_AVAILABLE:
            # 使用自定义实现
            # Use custom implementation
            self.custom_impl = CustomTransformerRegressor(epochs=epochs, debug_mode=debug_mode)
            warnings.warn("Using custom Transformer implementation, features may be limited")
        else:
            raise ImportError("TensorFlow not installed and custom Transformer implementation not found")
    
    def _transformer_encoder(self, inputs):
        """Build Transformer encoder layer, construct directly on input tensors to avoid creating multiple Model objects"""
        """Build Transformer encoder layer, construct directly on input tensors to avoid creating multiple Model objects"""
        x = inputs
        for i in range(self.num_layers):
            # Multi-head self-attention mechanism
            # 多头自注意力机制
            attention = MultiHeadAttention(
                key_dim=self.d_model, num_heads=self.num_heads, name=f"attention_{i}")(x, x)
            attention = Dropout(self.dropout_rate)(attention)
            attention = Add()([x, attention])
            attention = LayerNormalization(epsilon=1e-6)(attention)
            
            # Feed-forward network
            outputs = Dense(units=self.d_ff, activation="relu", name=f"ff_dense1_{i}")(attention)
            outputs = Dense(units=self.d_model, name=f"ff_dense2_{i}")(outputs)
            outputs = Dropout(self.dropout_rate)(outputs)
            outputs = Add()([attention, outputs])
            x = LayerNormalization(epsilon=1e-6)(outputs)
        
        return x
    
    def _build_model(self, input_shape):
        # Build complete Transformer regression model, optimize memory usage
        # 构建完整的Transformer回归模型，优化内存使用
        # 如果使用自定义实现，直接返回None
        # If using custom implementation, return None directly
        if hasattr(self, 'custom_impl'):
            return None
        
        # 根据输入特征数量动态调整模型大小，避免模型过大
        # Dynamically adjust model size based on number of input features
        feature_count = input_shape[1]
        
        # Limit model complexity for large feature sets
        # 对大特征集限制模型复杂度
        if feature_count > 50000:  # Very large feature set
            self.num_layers = 1  # only 1 layer
            self.d_model = 32    # min d_model
            self.d_ff = 128      # 最小前馈网络
            self.num_heads = 2   # only 2 attention heads
        elif feature_count > 10000:  # Large feature set
            self.num_layers = 1  # only 1 layer
            self.d_model = 32    # min d_model
            self.d_ff = 128      # 最小前馈网络
            self.num_heads = 4   # 4 attention heads
        elif feature_count > 1000:
            self.num_layers = max(1, min(self.num_layers, 2))  # max 2 layers
            self.d_model = max(32, min(self.d_model, 64))     # limit d_model size
            self.d_ff = max(128, min(self.d_ff, 256))         # Limit feed-forward network size / 限制前馈网络大小
            self.num_heads = min(self.num_heads, 4)           # 最多4个注意力头
        elif feature_count > 500:
            self.num_layers = max(1, min(self.num_layers, 3))  # max 3 layers
            self.d_model = max(32, min(self.d_model, 96))     # limit d_model size
            self.d_ff = max(128, min(self.d_ff, 384))         # 限制前馈网络大小
        
        # 输入层 / Input layer
        # Input layer
        inputs = Input(shape=(feature_count,))
        
        # 高维特征降维处理 / Dimensionality reduction for high-dimensional features
        # Dimensionality reduction for high-dimensional features
        if feature_count > 1000:
            # For large-scale features, add dimensionality reduction layer
            # 对于大规模特征，添加降维层
            reduction_factor = min(100, max(2, feature_count // 1000))  # Reduction factor / 降维因子
            reduced_dim = max(64, min(256, feature_count // reduction_factor))  # Reduced dimension / 降维后的维度
            x = Dense(reduced_dim, activation='relu')(inputs)
            x = Dropout(0.2)(x)  # Add dropout to reduce overfitting / 添加dropout减少过拟合
            # 进一步降维到d_model大小 / Further reduce to d_model size
            # Further reduce to d_model size
            x = Dense(self.d_model, activation='relu')(x)
        else:
            # 对特征维度进行调整，使其适合Transformer / Adjust feature dimension to fit Transformer
            # Adjust feature dimension to fit Transformer
            x = Dense(self.d_model, activation='relu')(inputs)
        
        # Use custom layer to add time dimension
        # 使用自定义层添加时间维度
        x = ExpandDimsLayer(axis=1)(x)
        # 添加Transformer编码器层（优化版本，直接在张量上构建） / Add Transformer encoder layers (optimized, build directly on tensors)
        # Add Transformer encoder layer (optimized version, built directly on tensors)
        x = self._transformer_encoder(x)
        
        # 使用内置函数移除时间维度，包装在Lambda层中（指定output_shape确保序列化兼容）
        # Use built-in function to remove time dimension, wrapped in Lambda layer (specify output_shape for serialization compatibility)
        x = tf.keras.layers.Lambda(
            lambda x: tf.squeeze(x, axis=1),
            output_shape=lambda s: (s[0], s[2])
        )(x)
        
        # 回归输出层 / Regression output layer
        # Regression output layer
        outputs = Dense(1)(x)
        
        # Build model
        # 构建模型
        model = Model(inputs=inputs, outputs=outputs)
        
        # Compile model
        # 编译模型
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def fit(self, X, y):
        """
        Train model / 训练模型
        
        Parameters:
        - X: Feature matrix / 特征矩阵
        - y: Target variable / 目标变量
        
        Returns:
        - self: model instance / 模型实例
        """
        import gc
        import time
        
        # Set training timeout (seconds)
        # 设置训练超时时间（秒）
        MAX_TRAIN_TIME = 300  # 5 minutes / 5分钟
        
        # If using custom implementation
        # 如果使用自定义实现
        if hasattr(self, 'custom_impl'):
            start_time = time.time()
            try:
                result = self.custom_impl.fit(X, y)
                if time.time() - start_time > MAX_TRAIN_TIME:
                    raise TimeoutError("Transformer training timeout")
                gc.collect()
                return result
            except Exception as e:
                gc.collect()
                raise
        
        # Convert to numpy array, optimize memory usage
        # 转换为numpy数组，优化内存使用
        if isinstance(X, pd.DataFrame):
            # Keep only numerical columns, reduce feature count
            # 只保留数值列，减少特征数量
            X = X.select_dtypes(include=[np.number]).values.astype(np.float32)
        if isinstance(y, pd.Series):
            y = y.values.astype(np.float32)
        
        # 对特征进行标准化 / Standardize features
        # Standardize features
        X_scaled = self.scaler.fit_transform(X)
        del X  # Release original data memory / 释放原始数据内存
        gc.collect()
        
        # Build model
        # 构建模型
        self.model = self._build_model(X_scaled.shape)
        
        # 提前停止回调 / Early stopping callback
        # Early stopping callback
        early_stopping = EarlyStopping(
            monitor='val_loss',
            # Reduce patience, stop faster
            patience=5,  # 减少耐心值，更快停止
            restore_best_weights=True
        )
        
        # Training time limit callback
        # 训练时间限制回调
        class TimeLimitCallback(tf.keras.callbacks.Callback):
            def __init__(self, max_time):
                super().__init__()
                self.max_time = max_time
                self.start_time = None
            
            def on_train_begin(self, logs=None):
                self.start_time = time.time()
            
            def on_epoch_end(self, epoch, logs=None):
                if time.time() - self.start_time > self.max_time:
                    self.model.stop_training = True
                    self.model.timeout_stopped = True
        
        time_limit_callback = TimeLimitCallback(MAX_TRAIN_TIME)
        
        # Train model
        try:
            # 训练模型 / Train model
            history = self.model.fit(
                X_scaled,
                y,
                batch_size=self.batch_size,
                epochs=self.epochs,
                validation_split=0.1,
                callbacks=[early_stopping, time_limit_callback],
                verbose=1 if self.debug_mode else 0
            )
            
            # 检查是否因超时停止 / Check if stopped due to timeout
            # Check if stopped due to timeout
            if hasattr(self.model, 'timeout_stopped') and self.model.timeout_stopped:
                raise TimeoutError("Transformer training timeout")
            
            # Store training history
            # 存储训练历史
            self.history = history.history
        except Exception as e:
            # 释放资源 / Release resources
            # Release resources
            del X_scaled, y
            gc.collect()
            raise
        
        # Free intermediate data memory
        # 释放中间数据内存
        del X_scaled, y
        gc.collect()
        
        return self
    
    def predict(self, X):
        """
        Predict
        
        Parameters:
        - X: Feature matrix / 特征矩阵
        
        返回: / Returns:
        - y_pred: Predicted Value
        """
        import gc
        # If using custom implementation
        # 如果使用自定义实现
        if hasattr(self, 'custom_impl'):
            result = self.custom_impl.predict(X)
            gc.collect()
            return result
        
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Convert to numpy array, optimize memory usage
        # 转换为numpy数组，优化内存使用
        if isinstance(X, pd.DataFrame):
            X = X.values.astype(np.float32)
        
        # 对特征进行标准化 / Standardize features
        # Standardize features
        X_scaled = self.scaler.transform(X)
        
        # Predict
        y_pred = self.model.predict(X_scaled, verbose=0)
        
        # 释放内存 / Free memory
        # Free memory
        del X_scaled
        gc.collect()
        
        # 将预测结果展平为一维数组 / Flatten prediction results to 1D array
        # Flatten prediction results to 1D array
        y_pred = y_pred.flatten()
        
        # 处理可能的异常值（例如NaN或无穷大）
        # Handle possible outliers (e.g., NaN or infinity)
        y_pred = np.nan_to_num(y_pred)
        
        return y_pred
    
    def save(self, filepath):
        """
        Save model / 保存模型
        
        Parameters:
        - filepath: Save path / 保存路径
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Create save directory
        # 创建保存目录
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save Keras model
        # 保存Keras模型
        model_path = filepath + '.keras'
        self.model.save(model_path)
        
        # 保存其他参数 / Save other parameters
        # Save other parameters
        params = {
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'd_model': self.d_model,
            'd_ff': self.d_ff,
            'dropout_rate': self.dropout_rate,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'debug_mode': self.debug_mode,
            'scaler_mean': self.scaler.mean_.tolist(),
            'scaler_scale': self.scaler.scale_.tolist()
        }
        params_path = filepath + '_params.json'
        with open(params_path, 'w') as f:
            json.dump(params, f)
    
    def load(self, filepath):
        """
        加载模型 / Load model
        
        Parameters:
        - filepath: Load path / 加载路径
        """
        # 加载参数 / Load parameters
        # Load parameters
        params_path = filepath + '_params.json'
        with open(params_path, 'r') as f:
            params = json.load(f)
        
        # Set parameters
        # 设置参数
        self.num_heads = params['num_heads']
        self.num_layers = params['num_layers']
        self.d_model = params['d_model']
        self.d_ff = params['d_ff']
        self.dropout_rate = params['dropout_rate']
        self.learning_rate = params['learning_rate']
        self.batch_size = params['batch_size']
        self.epochs = params['epochs']
        self.debug_mode = params['debug_mode']
        
        # Restore scaler
        # 恢复标准化器
        self.scaler.mean_ = np.array(params['scaler_mean'])
        self.scaler.scale_ = np.array(params['scaler_scale'])
        
        # 根据环境选择加载方式
        # Choose loading method based on environment
        if TF_AVAILABLE:
            # 如果TensorFlow可用，尝试加载KerasModel
            # If TensorFlow is available, try loading Keras model
            try:
                model_path = filepath + '.keras'
                if os.path.exists(model_path):
                    from tensorflow.keras.models import load_model
                    self.model = load_model(model_path)
                    self.custom_impl = False
                else:
                    # Try loading with joblib (custom implementation)
                    # 尝试Usingjoblib加载（自定义实现)
                    self.model = joblib.load(filepath + '.joblib') if os.path.exists(filepath + '.joblib') else None
                    self.custom_impl = True
            except Exception:
                # 加载失败时使用自定义实现
                # Use custom implementation when loading fails
                self.custom_impl = True
        else:
            # TensorFlow不可用，使用自定义实现
            # TensorFlow unavailable, use custom implementation
            self.custom_impl = True
            try:
                # 尝试加载joblib格式的Model
                # Try loading model in joblib format
                self.model = joblib.load(filepath + '.joblib') if os.path.exists(filepath + '.joblib') else None
            except Exception:
                # If no joblib model, create a simple fallback model
                # 如果没有joblibModel，创建一个简单的替代Model
                from sklearn.linear_model import Ridge
                self.model = Ridge(alpha=1.0)
        
        return self
        
class PhenotypePredictionSystem:
    """Phenotype prediction system, supports multiple models and custom trait selection, with added environmental factor processing"""
    """Phenotype prediction system, supports multiple models and custom trait selection, with added environmental factor processing"""
    
    def __init__(self, log_file=None,
                 output_root="phenotype_genotype_analysis_results",
                 pheno_id_col="sample_id",
                 geno_id_col="sample_id",
                 env_id_col="sample_id",  # 环境因子Sample ID列名
                 env_file=None,  # 环境因子文件路径
                 traits=None,
                 models=None,
                 max_iterations=MAX_ITERATIONS,
                 outlier_ratio=OUTLIER_RATIO,
                 max_total_outlier_ratio=MAX_TOTAL_OUTLIER,
                 cv_folds_small=CV_FOLDS_SMALL,
                 cv_folds_large=CV_FOLDS_LARGE,
                 final_cv_folds=FINAL_CV_FOLDS,
                 repeat_cv_times=REPEAT_CV_TIMES,
                 model_params=None
                 ):
        """Initialize prediction system, with added environmental factor file parameter"""
        """Initialize prediction system, with added environmental factor file parameter"""
        # Environmental factor configuration
        # 环境因子配置
        self.env_file = env_file  # Environmental factor file path / 环境因子文件路径
        self.env_id_col = env_id_col  # Environmental factor sample ID column name / 环境因子Sample ID列名
        self.env_data = None  # Store environmental factor data / 存储环境因子 data
        self.env_scaler = StandardScaler()  # Environmental factor scaler / 环境因子标准化器
        
        # 初始化目录结构 - 每运行创建一个带时间戳的唯一文件夹
        # Initialize directory structure - create a unique timestamped folder per run
        # 基础输出目录（用户指定的根目录)
        # Base output directory (user-specified root directory)
        self.base_output_dir = output_root
        # Create unique timestamped run directory
        # 创建带时间戳的唯一运行目录
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_root = os.path.join(self.base_output_dir, f"run_{self.timestamp}")
        
        # 设置所有输出目录
        # Set all output directories
        self.models_dir = os.path.join(self.output_root, "models")
        self.plots_dir = os.path.join(self.output_root, "plots")
        self.data_dir = os.path.join(self.output_root, "processed_data")
        self.cleaned_data_dir = os.path.join(self.output_root, "cleaned_data")
        self.outlier_dir = os.path.join(self.output_root, "outlier_samples")  # 存储剔除的样本
        
        # 日志配置 - Using固定的日志文件名
        # Logging configuration - use fixed log filename
        self.log_file = log_file if log_file else os.path.join(self.output_root, "run_log.txt")
        
        # 创建所有必要的目录（如果不存在)
        # Create all necessary directories (if not exist)
        os.makedirs(self.output_root, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.cleaned_data_dir, exist_ok=True)
        os.makedirs(self.outlier_dir, exist_ok=True)
        
        # 如果日志文件已存在，清空内容
        # If log file exists, clear its contents
        if os.path.exists(self.log_file):
            open(self.log_file, 'w').close()
        
        # 记录目录结构Info到日志
        # Log directory structure information
        self._log(f"Results will be saved to: {self.output_root}")
        self._log(f"Models will be saved to: {self.models_dir}")
        self._log(f"Plots will be saved to: {self.plots_dir}")
        self._log(f"Processed data will be saved to: {self.data_dir}")
        self._log(f"Cleaned data will be saved to: {self.cleaned_data_dir}")
        self._log(f"Outlier samples will be saved to: {self.outlier_dir}")
        
        # 样本清洗参数
        # Sample cleaning parameters
        self.max_iterations = max_iterations
        self.outlier_ratio = outlier_ratio
        self.max_total_outlier_ratio = max_total_outlier_ratio
        
        # Cross-validation parameters
        self.cv_folds_small = cv_folds_small
        self.cv_folds_large = cv_folds_large
        self.final_cv_folds = final_cv_folds
        self.repeat_cv_times = repeat_cv_times
        
        # 支持的Model列表（根据导入的库可用性动态添加)
        # Supported model list (dynamically added based on library availability)
        self.supported_models = ['rf', 'rr_blup', 'gblup']
        # 仅在对应库可用时添加Model
        # Only add model when the corresponding library is available
        if XGB_AVAILABLE:
            self.supported_models.append('xgboost')
        if LGB_AVAILABLE:
            self.supported_models.append('lightgbm')
        # 如果TensorFlow或自定义实现可用，添加transformerModel
        # If TensorFlow or custom implementation is available, add transformer model
        # 添加详细调试日志
        # Add detailed debug log
        self._log(f"Debug info - TF_AVAILABLE: {TF_AVAILABLE}")
        self._log(f"Debug info - CUSTOM_TRANSFORMER_AVAILABLE: {CUSTOM_TRANSFORMER_AVAILABLE}")
        self._log(f"Debug info - TF_AVAILABLE or CUSTOM_TRANSFORMER_AVAILABLE: {TF_AVAILABLE or CUSTOM_TRANSFORMER_AVAILABLE}")
        
        if TF_AVAILABLE or CUSTOM_TRANSFORMER_AVAILABLE:
            self.supported_models.append('transformer')
            self._log(f"Debug info - Added transformer to supported model list")
        else:
            self._log(f"Debug info - Did not add transformer to supported model list to supported model list")
        
        # model名称映射字典，支持简写
        # Model name mapping dictionary, supports abbreviations
        self.model_name_mapping = {
            'xgb': 'xgboost',
            'lgb': 'lightgbm'
        }
        
        # model名称拼写纠正字典，处理常见拼写Error
        # Model name spelling correction dictionary, handles common spelling errors
        self.model_spelling_correction = {
            'tansformer': 'transformer',
            'transfomer': 'transformer',
            'randomforest': 'rf',
            'random_forest': 'rf',
            'rrblup': 'rr_blup',
            'gblup': 'gblup'
        }
        
        # 处理用户输入的Model，转换简写并纠正拼写
        # Process user-input models, convert abbreviations and correct spelling
        if models is not None:
            self.models_to_use = []
            self._log(f"User-specified models: {', '.join(models)}")
            for model in models:
                # 首先尝试拼写纠正
                # First try spelling correction
                corrected_model = self.model_spelling_correction.get(model.lower(), model)
                if corrected_model != model:
                    self._log(f"  Detected spelling error: corrected '{model}' to '{corrected_model}'")
                # 然后转换简写为完整名称
                # Then convert abbreviations to full names
                mapped_model = self.model_name_mapping.get(corrected_model, corrected_model)
                if mapped_model != corrected_model:
                    self._log(f"  Converted abbreviation '{corrected_model}' to full name '{mapped_model}'")
                self.models_to_use.append(mapped_model)
        else:
            self.models_to_use = self.supported_models
            self._log(f"No models specified, will use all available models: {', '.join(self.supported_models)}")
        
        # 验证Model选择是否有效
        # Validate model selection
        invalid_models = [m for m in self.models_to_use if m not in self.supported_models]
        if invalid_models:
            self._log(f"Warning: The following models are not available in current environment: {', '.join(invalid_models)}")
            self._log(f"Models available in current environment: {', '.join(self.supported_models)}")
            # 过滤掉无效Model，只Using可用Model
            # Filter out invalid models, keep only available ones
            self.models_to_use = [m for m in self.models_to_use if m in self.supported_models]
            if not self.models_to_use:
                # 添加默认回退Model机制，当所有选择的Model都不可用时，自动Using随机森林
                # Add default fallback: when all selected models are unavailable, auto-use Random Forest
                default_model = 'rf'
                if default_model in self.supported_models:
                    self._log(f"All selected models are unavailable, will auto-use default model: {default_model}")
                    self.models_to_use = [default_model]
                else:
                    self._log("ERROR: All selected models and default model are unavailable, please check if dependencies are correctly installed")
                    self._log(f"Models available in current environment: {', '.join(self.supported_models)}")
                    raise ValueError(f"All selected models are unavailable. Models available in current environment:: {', '.join(self.supported_models)}")
        
        self._log(f"Final selected models: {', '.join(self.models_to_use)}")
        
        # 存储用户指定的Model目录（Predict时Using)
        # Store user-specified model directory (used during prediction)
        self.user_model_dir = None
        
        # 创建所需目录
        # Create required directories
        for dir_path in [self.output_root, self.models_dir, self.plots_dir,
                         self.data_dir, self.cleaned_data_dir, self.outlier_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        #  data配置
        # Data configuration
        self.pheno_id_col = pheno_id_col
        self.geno_id_col = geno_id_col
        # 支持的性状列表
        # Supported trait list
        self.supported_traits = ['Vegetative_Stages', 'TKW', 'Increase_Ckratio', 'PH', 'Effect_spike', 'GrainRate', 'Grain_number']
        self.traits = traits if traits is not None else self.supported_traits
        
        # 验证性状选择是否有效
        # Validate trait selection
        invalid_traits = [t for t in self.traits if t not in self.supported_traits]
        if invalid_traits:
            self._log(f"Invalid trait selection: {', '.join(invalid_traits)}, supported traits: {', '.join(self.supported_traits)}")
            raise ValueError(f"Invalid trait selection: {', '.join(invalid_traits)}")
        
        # 基因型编码规则
        # Genotype encoding rules
        self.genotype_encoding = {
            'A': 1, 'C': 2, 'G': 3, 'T': 4,
            'R': 5, 'Y': 6, 'S': 7, 'W': 8, 'K': 9, 'M': 10, '0': 11,
            '-': 12, 'N': 13, 'NA': None, '': None
        }
        
        # model参数配置
        # Model parameter configuration
        self.model_params = model_params if model_params else {}
        
        # 有效的基因型字符集
        # Valid genotype character set
        self.valid_genotype_chars = {'A', 'T', 'C', 'G', 'R', 'Y', 'S', 'W', 'K', 'M', '-', 'N', '0', ''}
        
        # 存储 data和Model
        # Store data and models
        self.merged_data = None  # Phenotype+Genotype data
        self.full_merged_data = None  # Phenotype+Genotype+环境因子 data
        self.models = {}  # {trait: {model_type: model_info}}
        self.scalers = {}  # {trait: scaler}
        self.valid_loci = {}  # {trait: list of loci}
        self.retained_samples = {}  # 记录每个表型保留的样本
        self.train_data = {}  # 存储训练 data，用于某些Model的Predict
        
        # 记录运行日志
        # Log run information
        self._log("="*50)
        self._log(f"Phenotype Prediction System initialized - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self._log(f"Results directory: {self.output_root}")
        self._log(f"Env factor file: {'Not specified' if not self.env_file else self.env_file}")
        self._log(f"Traits to analyze: {', '.join(self.traits)}")
        self._log(f"Models to use: {', '.join(self.models_to_use)}")
        self._log(f"Sample cleaning params: max iterations={max_iterations}, , removal ratio per iteration={outlier_ratio}")
        self._log(f"Sample deletion limit: total removed not exceeding {max_total_outlier_ratio*100}%")
        self._log(f"CV params: small sample {cv_folds_small}-fold, large sample {cv_folds_large}-fold, final validation {final_cv_folds}-fold, repeats {repeat_cv_times}")
        self._log("="*50 + "\n")
        
        # model自定义参数
        # Model custom parameters
        self.model_params = model_params if model_params else {}
    
    def _log(self, message):
        """Log message to file and console"""
        """Log message to file and console"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"
        print(log_message)
        
        if self.log_file:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(log_message + '\n')
            
    def _perform_correlation_analysis(self, predictions_df, trait_name):
        """
        自动进行correlation analysis：将预测结果 vs new_samples_traits.xlsx中的Sample Trait data进行对比
        
        参数：
            predictions_df: 预测结果DataFrame
            trait_name: 表型名称
        """
        try:
            # 检查new_samples_traits.xlsx文件是否存在
            # Check if new_samples_traits.xlsx file exists
            new_samples_traits_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "new_samples_traits.xlsx")
            if not os.path.exists(new_samples_traits_path):
                self._log(f"Warning: new_samples_traits.xlsx文件不存在, skippingcorrelation analysis")
                return
            
            # 读取new_samples_traits.xlsx文件
            # Read new_samples_traits.xlsx file
            self._log(f"正在读取new_samples_traits.xlsx进行correlation analysis...")
            actual_df = pd.read_excel(new_samples_traits_path)
            
            # 检查必要的列是否存在
            # Check if necessary columns exist
            if 'sample_id' not in actual_df.columns:
                self._log(f"Warning: new_samples_traits.xlsx missing 'sample_id'列, skippingcorrelation analysis")
                return
            
            # 检查表型列是否存在
            # Check if trait column exists
            actual_trait_col = trait_name
            if actual_trait_col not in actual_df.columns:
                # 如果直接Usingtrait_name找不到列，尝试寻找包含trait_name的列
                # If column not found by exact trait_name, try finding columns containing trait_name
                matching_cols = [col for col in actual_df.columns if trait_name in col]
                if matching_cols:
                    actual_trait_col = matching_cols[0]
                    self._log(f"Found matching column in new_samples_traits.xlsx: {actual_trait_col}")
                else:
                    self._log(f"Warning: No column related to '{trait_name}' related column, skippingcorrelation analysis")
                    return
            
            # 合并预测结果和实际Trait data
            # Merge predictions with actual phenotype data
            merged_df = pd.merge(predictions_df, actual_df[['sample_id', actual_trait_col]], 
                                on='sample_id', how='inner')
            
            # 检查是否有匹配的样本
            # Check if there are matching samples
            if merged_df.empty:
                self._log(f"Warning: No matching sample_id found, cannot perform correlation analysis")
                return
            
            self._log(f"Found {len(merged_df)}  matching samples for correlation analysis")
            
            # 准备correlation analysis结果字典
            # Prepare correlation analysis results dictionary
            correlation_results = {}
            
            # 为预测结果文件中的所有数值型列（除了sample_id)计算相关性
            # Calculate correlation for all numeric columns (except sample_id) in predictions
            for pred_col in predictions_df.columns:
                if pred_col != 'sample_id':  # 跳过sample_id列
                    # 检查列是否为数值型, skipping字符串Type的列（如最佳ModelInfo列)
                    # Check if column is numeric, skip string columns (e.g., best model info column)
                    if pd.api.types.is_numeric_dtype(predictions_df[pred_col]):
                        # 确保Predict列和实际列都有数值
                        # Ensure both prediction and actual columns have numeric values
                        valid_data = merged_df.dropna(subset=[pred_col, actual_trait_col])
                        
                        if len(valid_data) < 5:  # Sample Count太少无法计算有意义的相关性
                            continue
                        
                        try:
                            # 计算相关性
                            # Calculate correlation
                            pearson_corr = valid_data[pred_col].corr(valid_data[actual_trait_col], method='pearson')
                            spearman_corr = valid_data[pred_col].corr(valid_data[actual_trait_col], method='spearman')
                            
                            correlation_results[pred_col] = {
                                'Pearson Correlation': pearson_corr,
                                'Spearman Correlation': spearman_corr,
                                'Sample Count': len(valid_data)
                            }
                            self._log(f"  Calculating correlation for column {pred_col} complete")
                        except Exception as e:
                            self._log(f"  Calculating correlation for column {pred_col} error: {str(e)}")
                    else:
                        self._log(f"  Skipping non-numeric column {pred_col}  correlation analysis")
                    
                    self._log(f"{pred_col} vs {actual_trait_col} Correlation: Pearson={pearson_corr:.4f},,, Spearman={spearman_corr:.4f}")
            
            # 如果没有找到可分析的Predict列, skipping后续步骤
            # If no analyzable prediction columns found, skip subsequent steps
            if not correlation_results:
                self._log(f"Warning: No analyzable prediction columns found, cannot perform correlation analysis")
                return
            
            # 保存correlation analysis结果
            # Save correlation analysis results
            corr_results_path = os.path.join(self.output_root, f"{trait_name}_correlation analysis_results.csv")
            pd.DataFrame(correlation_results).T.to_csv(corr_results_path)
            self._log(f"Correlation analysis results saved to: {corr_results_path}")
            
            # 创建相关性图表目录
            # Create correlation plot directory
            corr_plots_dir = os.path.join(self.output_root, "correlation analysis_plots")
            os.makedirs(corr_plots_dir, exist_ok=True)
            
            # 为所有Predict列Generating 散点图
            # Generate scatter plots for all prediction columns
            self._log(f"Generating scatter plots for each prediction column against actual values...")
            for pred_col in correlation_results.keys():
                try:
                    plt.figure(figsize=(10, 8))
                    sns.scatterplot(x=merged_df[pred_col], y=merged_df[actual_trait_col], alpha=0.7)
                    
                    # 添加回归线
                    # Add regression line
                    sns.regplot(x=merged_df[pred_col], y=merged_df[actual_trait_col], scatter=False, color='red')
                    
                    # 计算并显示相关性
                    # Calculate and display correlation
                    valid_data = merged_df.dropna(subset=[pred_col, actual_trait_col])
                    if len(valid_data) >= 5:
                        pearson_corr = valid_data[pred_col].corr(valid_data[actual_trait_col], method='pearson')
                        plt.title(f'{pred_col} vs {actual_trait_col} Correlation (r={pearson_corr:.4f})', fontsize=14)
                    
                    plt.xlabel(f'Predicted Value: {pred_col}', fontsize=12)
                    plt.ylabel(f'Actual Value: {actual_trait_col}', fontsize=12)
                    plt.grid(True, linestyle='--', alpha=0.7)
                    
                    # 保存散点图，Using安全的文件名
                    # Save scatter plot with safe filename
                    safe_pred_col = pred_col.replace('/', '_').replace('\\', '_')
                    scatter_plot_path = os.path.join(corr_plots_dir, f"{trait_name}_{safe_pred_col}_scatter_plot.png")
                    plt.savefig(scatter_plot_path, dpi=300, bbox_inches='tight')
                    plt.close()
                    self._log(f"  Scatter plot saved to: {scatter_plot_path}")
                except Exception as e:
                    self._log(f"  Generating {pred_col} scatter plot error: {str(e)}")
            
            # Generating 相关性热图
            # Generate correlation heatmap
            if len(correlation_results) >= 2:
                try:
                    # 准备相关性矩阵 data（包括Actual Value列)
                    # Prepare correlation matrix data (including actual value column)
                    corr_matrix_data = []
                    # 包含Predict列和Actual Value列
                    # Include prediction columns and actual value column
                    all_cols = list(correlation_results.keys()) + [actual_trait_col]
                    
                    for i, col1 in enumerate(all_cols):
                        row = []
                        for j, col2 in enumerate(all_cols):
                            if i == j:
                                row.append(1.0)  # 自相关为1
                            else:
                                # 确保两列都存在于merged_df中
                                # Ensure both columns exist in merged_df
                                if col1 in merged_df.columns and col2 in merged_df.columns:
                                    valid_data = merged_df.dropna(subset=[col1, col2])
                                    if len(valid_data) >= 5:
                                        corr = valid_data[col1].corr(valid_data[col2], method='pearson')
                                        row.append(corr)
                                    else:
                                        row.append(np.nan)
                                else:
                                    row.append(np.nan)
                        corr_matrix_data.append(row)
                    
                    # 创建相关性热图
                    # Create correlation heatmap
                    plt.figure(figsize=(14, 12))
                    sns.heatmap(corr_matrix_data, annot=True, cmap='coolwarm', vmin=-1, vmax=1,
                              xticklabels=all_cols, yticklabels=all_cols)
                    plt.title(f'{trait_name} 预测结果 vs Actual Value的相关性热图', fontsize=14)
                    plt.xticks(rotation=45, ha='right')
                    plt.tight_layout()
                    
                    # 保存热图
                    # Save heatmap
                    heatmap_path = os.path.join(corr_plots_dir, f"{trait_name}_correlation_heatmap.png")
                    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
                    plt.close()
                    self._log(f"Correlation heatmap saved to: {heatmap_path}")
                except Exception as e:
                    self._log(f"Error generating correlation heatmap: {str(e)}")
                
        except Exception as e:
            self._log(f"Error during correlation analysis: {str(e)}")
    
    def _force_clean_column(self, col_series):
        """Force clean single column data, ensure no invalid characters, optimize memory usage"""
        """Force clean single column data, ensure no invalid characters, optimize memory usage"""
        # Using向量化操作替代逐行apply，减少内存占用
        # Use vectorized operations instead of row-by-row apply to reduce memory usage
        col_series = col_series.astype(str).str.strip().str.upper()
        mask = ((col_series.str.len() != 1) | (~col_series.isin(self.valid_genotype_chars)))
        col_series.loc[mask] = 'N'
        return col_series
    
    def clean_genotype_data(self, geno_data):
        """Enhanced genotype data cleaning, ensure 100% no invalid characters, optimize memory usage"""
        """Enhanced genotype data cleaning, ensure 100% no invalid characters, optimize memory usage"""
        self._log("\n" + "="*50)
        self._log("1.1 Genotype Data Force Cleaning")
        self._log("="*50)
        
        # 区分Sample ID列和位点列
        # Distinguish sample ID column and locus columns
        sample_id_col = 'sample_id'
        locus_cols = [col for col in geno_data.columns if col != sample_id_col]
        self._log(f"Found {len(locus_cols)} locus columns and 1 sample ID column")
        
        # 统计清洗前后的无效Value数量
        # Count invalid values before and after cleaning
        pre_clean_invalid = 0
        
        # Using向量化操作批量处理所有位点列，大幅提高性能
        # Use vectorized operations to batch process all locus columns for performance improvement
        # 1. 先将所有位点列转换为字符串并清洗
        # 1. First convert all locus columns to strings and clean
        geno_data[locus_cols] = geno_data[locus_cols].astype(str).apply(lambda x: x.str.upper().str.strip())
        
        # 2. Using分批处理方法，避免内存不足
        # 2. Use batch processing to avoid running out of memory
        self._log("Counting and cleaning invalid values...")
        
        pre_clean_invalid = 0
        
        # 将位点列分成多个批处理，每个批包含1000列
        # Split locus columns into multiple batches, each containing 1000 columns
        batch_size = 1000
        num_batches = len(locus_cols) // batch_size + 1
        
        for batch_idx in range(num_batches):
            # 获取当前批的列
            # Get columns for current batch
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(locus_cols))
            batch_cols = locus_cols[start_idx:end_idx]
            
            # 统计当前批的无效Value
            # Count invalid values in current batch
            batch_invalid = 0
            for locus in batch_cols:
                geno_data[locus] = geno_data[locus].astype(str).str.upper().str.strip()
                invalid_mask = (geno_data[locus].str.len() != 1) | (~geno_data[locus].isin(self.valid_genotype_chars))
                batch_invalid += invalid_mask.sum()
            pre_clean_invalid += batch_invalid
            
            # 替换当前批的无效Value为'N'
            # Replace invalid values in current batch with 'N'
            for locus in batch_cols:
                geno_data[locus] = np.where(
                    (geno_data[locus].str.len() != 1) | (~geno_data[locus].isin(self.valid_genotype_chars)),
                    'N',
                    geno_data[locus]
                )
            
            # 释放内存 / Free memory
            # Free memory
            del batch_cols
        
        # 输出Cleaning statistics
        # Output cleaning statistics
        self._log("\nCleaning statistics:")
        self._log(f"Total invalid values before cleaning: {pre_clean_invalid}")
        self._log(f"Total invalid values after cleaning: 0")
        self._log(f"Cleaning completion rate: 100.00%" if pre_clean_invalid > 0 else "No invalid values to clean")
        
        # 释放内存 / Free memory
        # Free memory
        import gc
        gc.collect()
        
        return geno_data
    
    def load_env_data(self):
        """Load and preprocess environmental factor data (columns 2 to 59)"""
        """Load and preprocess environmental factor data (columns 2 to 59)"""
        if not self.env_file or not os.path.exists(self.env_file):
            self._log("\nNo valid environmental factor file specified, will not use env factor data")
            return False
        
        try:
            self._log("\n" + "="*50)
            self._log("1.2 Load Environmental Factor Data")
            self._log("="*50)
            self._log(f"Loading env factor data: {self.env_file}")
            
            # 读取环境因子 data
            # Read environmental factor data
            env_data = pd.read_excel(
                self.env_file,
                na_values=['NA', 'na', 'Na', ''],
                keep_default_na=True,
                dtype={self.env_id_col: str}  # Sample ID强制为字符串
            )
            env_data.columns = env_data.columns.str.strip()
            
            # 检查并标准化Sample ID列名
            # Check and standardize sample ID column name
            if self.env_id_col not in env_data.columns:
                error_msg = f"Environmental factor data not found'{self.env_id_col}'列，请检查列名"
                self._log(f"Error: {error_msg}")
                raise ValueError(error_msg)
            env_data = env_data.rename(columns={self.env_id_col: 'sample_id'})
            self._log(f"Raw env factor data shape: {env_data.shape} (samples × env factors)")
            
            # 提取第二列至第五十九列（索引1到58)
            # Extract columns 2 to 59 (index 1 to 58)
            if len(env_data.columns) < 60:
                self._log(f"Warning: Env factor data has fewer than 60 columns, will use all available columns (excluding sample ID)")
                # 除Sample ID外的所有列，排除非数值Type的列
                # All columns except sample ID, exclude non-numeric columns
                env_features = [col for col in env_data.columns if col != 'sample_id' and col != '编号' and env_data[col].dtype in ['int64', 'float64']]
            else:
                # 第二列至第五十九列，排除可能的Repeat sample_id列和非数值Type的列
                # Columns 2 to 59, exclude duplicate sample_id and non-numeric columns
                env_features = [col for col in env_data.columns[1:60] if col != 'sample_id' and col != '编号' and env_data[col].dtype in ['int64', 'float64']]
            
            self._log(f"Number of env factor columns used: {len(env_features)}")
            
            # 检查环境因子 data中的缺失Value
            # Check for missing values in environmental factor data
            missing_env = env_data[env_features].isnull().sum().sum()
            if missing_env > 0:
                self._log(f"Found {missing_env} missing values, will fill with mean")
                env_data[env_features] = env_data[env_features].fillna(env_data[env_features].mean())
            
            # 保存原始环境因子 data
            # Save raw environmental factor data
            env_raw_path = os.path.join(self.cleaned_data_dir, "raw_environment_data.csv")
            env_data.to_csv(env_raw_path, index=False)
            
            # 存储环境因子 data
            # Store environmental factor data
            self.env_data = env_data[['sample_id'] + list(env_features)]
            self._log(f"Env factor data processing complete, shape: {self.env_data.shape}")
            
            return True
            
        except Exception as e:
            self._log(f"Env factor data loading failed: {str(e)}, will not use env factors")
            self.env_data = None
            return False
    
    def load_and_preprocess_data(self, pheno_file, geno_file):
        """Load and preprocess data, with added merging of environmental factor and genotype data"""
        """Load and preprocess data, with added merging of environmental factor and genotype data"""
        self._log("\n" + "="*50)
        self._log("1. Data Loading and Preprocessing")
        self._log("="*50)
        
        # Loading trait data
        # Load phenotype data
        try:
            self._log(f"Loading phenotype data: {pheno_file}")
            pheno_data = pd.read_excel(
                pheno_file,
                na_values=['NA', 'na', 'Na', ''],
                keep_default_na=True,
                dtype={self.pheno_id_col: str}  # Sample ID强制为字符串
            )
            pheno_data.columns = pheno_data.columns.str.strip()
        except Exception as e:
            self._log(f"Phenotype data loading failed: {str(e)}")
            raise
        
        # 检查并标准化Sample ID列名
        # Check and standardize sample ID column name
        if self.pheno_id_col not in pheno_data.columns:
            error_msg = f"Phenotype data not found'{self.pheno_id_col}'列，请检查列名"
            self._log(f"Error: {error_msg}")
            raise ValueError(error_msg)
        pheno_data = pheno_data.rename(columns={self.pheno_id_col: 'sample_id'})
        self._log(f"Phenotype data shape: {pheno_data.shape} (samples × features)")
        
        # 验证指定的性状是否都存在于Trait data中
        # Verify all specified traits exist in phenotype data
        missing_traits = [trait for trait in self.traits if trait not in pheno_data.columns]
        if missing_traits:
            error_msg = f"Phenotype data not found以下性状: {', '.join(missing_traits)}"
            self._log(f"Error: {error_msg}")
            raise ValueError(error_msg)
        self._log(f"Confirmed all specified traits exist in phenotype data: {', '.join(self.traits)}")
        
        # 加载基因型 data
        # Load genotype data
        try:
            self._log(f"\nLoading genotype data: {geno_file}")
            # 优化：不Usingdtype=str，让pandas自动推断Type，减少内存占用
            # Optimization: don't use dtype=str, let pandas auto-infer types to reduce memory
            geno_data = pd.read_csv(
                geno_file,
                sep='\t',
                header=0,
                keep_default_na=False,  # 不自动将空字符串转为NaN
                na_filter=False,  # 禁用NaN过滤，保留原始 data
                low_memory=True  # 分块读取，减少内存峰Value
            )
            geno_data.columns = geno_data.columns.str.strip()
        except Exception as e:
            self._log(f"Genotype data loading failed: {str(e)}")
            raise
        
        # 检查并标准化Sample ID列名
        # Check and standardize sample ID column name
        if self.geno_id_col not in geno_data.columns:
            error_msg = f"Genotype data not found'{self.geno_id_col}'列，请检查列名"
            self._log(f"Error: {error_msg}")
            raise ValueError(error_msg)
        geno_data = geno_data.rename(columns={self.geno_id_col: 'sample_id'})
        self._log(f"Genotype data shape: {geno_data.shape} (samples × features)")
        
        # 强制清洗基因型 data
        # Force clean genotype data
        cleaned_geno = self.clean_genotype_data(geno_data.copy())
        
        # 保存清洗后的基因型 data
        # Save cleaned genotype data
        cleaned_geno_path = os.path.join(self.cleaned_data_dir, "cleaned_genotype_data.txt")
        cleaned_geno.to_csv(cleaned_geno_path, sep='\t', index=False)
        self._log(f"Cleaned genotype data saved to: {cleaned_geno_path}")
        
        # 样本匹配分析
        # Sample matching analysis
        pheno_samples = set(pheno_data['sample_id'])
        geno_samples = set(cleaned_geno['sample_id'])
        common_samples = pheno_samples & geno_samples
        
        self._log(f"\nSample matching:")
        self._log(f"  Phenotype samples: {len(pheno_samples)}")
        self._log(f"  Genotype samples: {len(geno_samples)}")
        self._log(f"  Common samples: {len(common_samples)}")
        
        if len(common_samples) < 5:
            error_msg = f"Too few common samples ({len(common_samples)}), cannot perform valid analysis"
            self._log(f"Error: {error_msg}")
            raise ValueError(error_msg)
        
        # 基因型 data编码（字符串→数值)
        # Genotype data encoding (string to numeric)
        self._log("\nGenotype data encoding (string to numeric)...")
        locus_columns = [col for col in cleaned_geno.columns if col != 'sample_id']
        
        # Using分批处理来减少内存占用
        # Use batch processing to reduce memory usage
        batch_size = 1000  # 每批处理1000列
        num_batches = (len(locus_columns) + batch_size - 1) // batch_size
        
        for i in range(num_batches):
            # 获取当前批的列
            # Get columns for current batch
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(locus_columns))
            batch_cols = locus_columns[start_idx:end_idx]
            
            # 对当前批的列执行编码
            # Encode columns in current batch
            for col in batch_cols:
                cleaned_geno[col] = cleaned_geno[col].map(self.genotype_encoding)
            
            # 替换None为NaN并确保数值Type
            # Replace None with NaN and ensure numeric type
            for col in batch_cols:
                cleaned_geno[col] = cleaned_geno[col].apply(lambda x: np.nan if x is None else x)
                if not pd.api.types.is_numeric_dtype(cleaned_geno[col]):
                    cleaned_geno[col] = pd.to_numeric(cleaned_geno[col], errors='coerce')
            
            # 清理内存
            # Clean memory
            import gc
            gc.collect()
        
        # 最终清理
        # Final cleanup
        import gc
        gc.collect()
        
        # 合并表型和基因型 data
        # Merge phenotype and genotype data
        self.merged_data = pd.merge(
            pheno_data,
            cleaned_geno,
            on='sample_id',
            how='inner'
        )
        self._log(f"\nPhenotype+Genotype merged data shape: {self.merged_data.shape} (samples × features)")
        
        # 加载环境因子 data并合并（如果指定)
        # Load environmental factor data and merge (if specified)
        self.load_env_data()
        self.full_merged_data = self.merged_data.copy()
        
        if self.env_data is not None:
            # 环境因子 vs 样本匹配分析
            # Environmental factor and sample matching analysis
            env_samples = set(self.env_data['sample_id'])
            full_common_samples = common_samples & env_samples
            self._log(f"\nEnvironmental factor sample matching:")
            self._log(f"  Env factor samples: {len(env_samples)}")
            self._log(f"  Phenotype+Genotype+Env factor common samples: {len(full_common_samples)}")
            
            if len(full_common_samples) < 5:
                self._log(f"Warning: 三者Too few common samples ({len(full_common_samples)}), will not use env factor data")
                self.env_data = None
            else:
                # 合并环境因子 data
                # Merge environmental factor data
                self.full_merged_data = pd.merge(
                    self.full_merged_data,
                    self.env_data,
                    on='sample_id',
                    how='inner'
                )
                self._log(f"Phenotype+Genotype+Env factor merged data shape: {self.full_merged_data.shape}")
                
                # 提取环境因子特征列
                # Extract environmental factor feature columns
                env_feature_cols = [col for col in self.env_data.columns if col != 'sample_id']
                
                # 调试：检查合并后的 data中是否includes env factors特征列
                # Debug: check if merged data contains environmental factor feature columns
                merged_columns = set(self.full_merged_data.columns)
                missing_cols = [col for col in env_feature_cols if col not in merged_columns]
                if missing_cols:
                    self._log(f"Warning: Missing env factor columns in merged data: {missing_cols}")
                    # 查找实际的环境因子列名（可能由于合并冲突添加了后缀)
                    # Find actual environmental factor column names (may have suffixes from merge conflicts)
                    actual_env_cols = []
                    for col in env_feature_cols:
                        if col in merged_columns:
                            actual_env_cols.append(col)
                        elif f"{col}_x" in merged_columns:
                            actual_env_cols.append(f"{col}_x")
                        elif f"{col}_y" in merged_columns:
                            actual_env_cols.append(f"{col}_y")
                    env_feature_cols = actual_env_cols
                    self._log(f"Using actually found env factor columns: {env_feature_cols}")
                
                # 对环境因子进行Z-Score标准化
                # Perform Z-Score standardization on environmental factors
                self._log(f"Performing Z-Score standardization on {len(env_feature_cols)} env factor columns...")
                self.full_merged_data[env_feature_cols] = self.env_scaler.fit_transform(
                    self.full_merged_data[env_feature_cols]
                )
                
                # 保存标准化后的环境因子 data
                # Save standardized environmental factor data
                env_scaled_path = os.path.join(self.cleaned_data_dir, "scaled_environment_data.csv")
                self.full_merged_data[['sample_id'] + env_feature_cols].to_csv(env_scaled_path, index=False)
                self._log(f"Standardized env factor data saved to: {env_scaled_path}")
        
        # 保存处理后的 data
        # Save processed data
        merged_path = os.path.join(self.data_dir, "merged_data.csv")
        self.merged_data.to_csv(merged_path, index=False)
        
        if self.env_data is not None:
            full_merged_path = os.path.join(self.data_dir, "full_merged_data.csv")
            self.full_merged_data.to_csv(full_merged_path, index=False)
            self._log(f"Merged data with env factors saved to: {full_merged_path}")
        
        self._log(f"Phenotype+Genotype merged data saved to: {merged_path}")
        
        return self.full_merged_data if self.env_data is not None else self.merged_data
    
    def explore_data(self):
        """ data探索 vs 可视化，新增环境因子分析"""
        """Data exploration and visualization, with added environmental factor analysis"""
        if self.merged_data is None:
            error_msg = "Please load data first (call load_and_preprocess_data method)"
            self._log(f"Error: {error_msg}")
            raise ValueError(error_msg)
        
        self._log("\n" + "="*50)
        self._log("2. Data Exploration and Visualization")
        self._log("="*50)
        
        # Trait data统计
        # Phenotype data statistics
        self._log("\nPhenotype data basic statistics:")
        pheno_stats = self.merged_data[self.traits].describe()
        self._log(pheno_stats.to_string())
        
        # 保存表型统计
        # Save phenotype statistics
        pheno_stats_path = os.path.join(self.data_dir, "phenotype_statistics.csv")
        pheno_stats.to_csv(pheno_stats_path)
        self._log(f"Phenotype statistics saved to: {pheno_stats_path}")
        
        # 表型缺失Value分析
        # Phenotype missing value analysis
        missing_pheno = self.merged_data[self.traits].isnull().sum().to_frame('缺失Value数量')
        missing_pheno['Missing Ratio (%)'] = (missing_pheno['缺失Value数量'] / len(self.merged_data) * 100).round(2)
        self._log("\nPhenotype missing value summary:")
        self._log(missing_pheno.to_string())
        
        # 保存缺失Value统计
        # Save missing value statistics
        missing_path = os.path.join(self.data_dir, "phenotype_missing_stats.csv")
        missing_pheno.to_csv(missing_path)
        
        # 表型缺失Value热图
        # Phenotype missing value heatmap
        plt.figure(figsize=(12, 8))
        sns.heatmap(self.merged_data[self.traits].isnull(), cbar=False, cmap='viridis')
        plt.title('Trait data缺失ValueDistribution')
        missing_heatmap_path = os.path.join(self.plots_dir, "phenotype_missing_heatmap.png")
        plt.tight_layout()
        plt.savefig(missing_heatmap_path, dpi=300)
        plt.close()
        self._log(f"Phenotype missing value heatmap saved to: {missing_heatmap_path}")
        
        # 表型Distribution直方图
        # Phenotype distribution histogram
        n_traits = len(self.traits)
        n_cols = 3
        n_rows = (n_traits + n_cols - 1) // n_cols
        
        plt.figure(figsize=(5 * n_cols, 4 * n_rows))
        for i, trait in enumerate(self.traits, 1):
            plt.subplot(n_rows, n_cols, i)
            sns.histplot(self.merged_data[trait].dropna(), kde=True, color='#2E86AB')
            plt.title(f'{trait} Distribution')
            plt.xlabel('Value')
            plt.ylabel('Frequency')
        
        dist_path = os.path.join(self.plots_dir, "phenotype_distribution_histogram.png")
        plt.tight_layout()
        plt.savefig(dist_path, dpi=300)
        plt.close()
        self._log(f"Phenotype distribution histogram saved to: {dist_path}")
        
        # 表型correlation analysis
        # Phenotype correlation analysis
        plt.figure(figsize=(10, 8))
        corr = self.merged_data[self.traits].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm', fmt=".2f",
                   square=True, linewidths=.5, cbar_kws={"shrink": .8})
        plt.title('Phenotype Correlation Heatmap')
        corr_path = os.path.join(self.plots_dir, "phenotype_correlation_heatmap.png")
        plt.tight_layout()
        plt.savefig(corr_path, dpi=300)
        plt.close()
        self._log(f"Phenotype correlation heatmap saved to: {corr_path}")
        
        # 如果Using环境因子，增加环境因子分析
        # If using environmental factors, add environmental factor analysis
        if self.env_data is not None:
            # 获取环境因子列名（原始)
            # Get environmental factor column names (original)
            original_env_cols = [col for col in self.env_data.columns if col != 'sample_id']
            
            # 查找合并后 data中实际存在的环境因子列名（处理列名冲突导致的后缀问题)
            # Find actual env factor column names in merged data (handle suffix issues)
            actual_env_cols = []
            for col in original_env_cols:
                # 检查原始列名或带_x/_y后缀的列名
                # Check for original column names or those with _x/_y suffixes
                if col in self.full_merged_data.columns:
                    actual_env_cols.append(col)
                elif f"{col}_x" in self.full_merged_data.columns:
                    actual_env_cols.append(f"{col}_x")
                elif f"{col}_y" in self.full_merged_data.columns:
                    actual_env_cols.append(f"{col}_y")
            
            # 只显示前10个环境因子
            # Only show first 10 environmental factors
            actual_env_cols = actual_env_cols[:10]
            
            if actual_env_cols:
                self._log("\nEnv factor data analysis:")
                env_stats = self.full_merged_data[actual_env_cols].describe()
                self._log(env_stats.to_string())
                
                # 环境因子correlation analysis（只分析前10个因子，避免图表过大)
                # Environmental factor correlation analysis (only analyze first 10 factors)
                if len(actual_env_cols) >= 2:
                    plt.figure(figsize=(12, 10))
                    env_corr = self.full_merged_data[actual_env_cols].corr()
                    mask = np.triu(np.ones_like(env_corr, dtype=bool))
                    sns.heatmap(env_corr, mask=mask, annot=True, cmap='coolwarm', fmt=".2f",
                               square=True, linewidths=.5, cbar_kws={"shrink": .8})
                    plt.title('Env Factor Correlation Heatmap (Top 10 Factors)')
                    env_corr_path = os.path.join(self.plots_dir, "env_correlation_heatmap.png")
                    plt.tight_layout()
                    plt.savefig(env_corr_path, dpi=300)
                    plt.close()
                    self._log(f"Env factor correlation heatmap saved to: {env_corr_path}")
            else:
                self._log("\nWarning: No env factor columns found")
        
    def prepare_trait_data(self, trait, sample_ids=None):
        """Prepare training data for a specific trait, supporting genotype + env factor merged data"""
        """Prepare training data for a specific trait, supporting genotype + env factor merged data"""
        if self.merged_data is None:
            error_msg = "Please load data first (call load_and_preprocess_data method)"
            self._log(f"Error: {error_msg}")
            raise ValueError(error_msg)
        
        # 选择要Using的 data集（includes env factors或不包含)
        # Select the dataset to use (with or without environmental factors)
        data_source = self.full_merged_data if self.env_data is not None else self.merged_data
        
        # 如果指定了Sample ID，则只Using这些样本
        # If sample IDs are specified, only use those samples
        if sample_ids is not None:
            valid_data = data_source[
                data_source['sample_id'].isin(sample_ids) &
                data_source[trait].notna()
            ].copy()
        else:
            valid_data = data_source.dropna(subset=[trait]).copy()
            
        valid_samples = len(valid_data)
        
        if valid_samples < 20:
            self._log(f"  Trait {trait} has insufficient valid samples ({valid_samples} < 20), cannot train model")
            return None
        
        # 分离特征和目标变量
        # Separate features and target variable
        # 排除Sample ID和表型列
        # Exclude sample ID and phenotype columns
        exclude_cols = ['sample_id'] + self.traits
        feature_cols = [col for col in data_source.columns if col not in exclude_cols]
        
        X = valid_data[feature_cols].copy()
        y = valid_data[trait].copy()
        sample_ids_series = valid_data['sample_id'].copy()  # 保留Sample ID用于后续筛选
        
        # 验证特征矩阵是否为纯数值Type
        # Verify feature matrix is purely numeric
        non_numeric_cols = [col for col in X.columns if not pd.api.types.is_numeric_dtype(X[col])]
        if non_numeric_cols:
            self._log(f"  Warning: Found non-numeric columns {non_numeric_cols}, forcing conversion to float")
            X[non_numeric_cols] = X[non_numeric_cols].apply(pd.to_numeric, errors='coerce')
        
        # 筛选有效特征（缺失率≤20%)
        # Filter valid features (missing rate <= 20%)
        missing_ratio = X.isna().mean(axis=0)
        valid_features = missing_ratio[missing_ratio <= 0.2].index.tolist()
        
        if len(valid_features) < 15:
            self._log(f"  Trait {trait} has insufficient valid features ({len(valid_features)} < 15), cannot train model")
            return None
        
        # 填充缺失Value（均Value填充)
        # Fill missing values (mean imputation)
        X = X[valid_features]
        X = X.fillna(X.mean())
        
        # 再验证：确保无NaNValue
        # Verify again: ensure no NaN values
        if X.isna().sum().sum() > 0:
            self._log(f"  Warning: After imputation, still {X.isna().sum().sum()} NaN values, filling with 0")
            X = X.fillna(0)
        
        #  data标准化（环境因子已提前标准化，这里对基因型特征标准化)
        # Data standardization (env factors already standardized; standardize genotype features here)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 划分Training Set和Validation Set，对于小样本集Using更大的Validation Set比例
        # Split into training and validation sets; larger validation ratio for small samples
        if valid_samples < 100:
            test_size = 0.4  # 小样本集Using40%作为Validation Set
        elif valid_samples < 500:
            test_size = 0.3  # 中等样本集Using30%作为Validation Set
        else:
            test_size = 0.2  # 大样本集Using20%作为Validation Set
            
        X_train, X_val, y_train, y_val, train_ids_series, val_ids_series = train_test_split(
            X_scaled, y, sample_ids_series,
            test_size=test_size,
            random_state=42,
            shuffle=True
        )
        
        # 转换为DataFrame以保留索引Info
        # Convert to DataFrame to preserve index information
        train_ids = train_ids_series.to_frame(name='sample_id')
        val_ids = val_ids_series.to_frame(name='sample_id')
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'y_train': y_train,
            'y_val': y_val,
            'X_original': X,  # 原始未标准化 data，用于某些Model
            'train_ids': train_ids,  # Training SetSample ID (DataFrame)
            'val_ids': val_ids,      # Validation SetSample ID (DataFrame)
            'scaler': scaler,
            'valid_features': valid_features,  # 原先是valid_loci，现在包括环境因子
            'sample_count': valid_samples,
            'feature_count': len(valid_features),
            'has_env_data': self.env_data is not None  # 标记是否includes env factors
        }
    
    def get_model(self, model_type, sample_count):
        """Return the corresponding Model and parameter grid based on Model type and sample count"""
        """Return the corresponding model and parameter grid based on model type and sample count"""
        # 根据Sample Count量选择合适的交叉验证-fold数
        # Select appropriate cross-validation folds based on sample count
        cv_folds = self.cv_folds_small if sample_count < 50 else self.cv_folds_large
        
        if model_type == 'rf':  # 随机森林
            # 调整参数网格，优先考虑控制树深度和分枝数的参数来防止过拟合
            # Adjust parameter grid, prioritize controlling tree depth and branching to prevent overfitting
            if sample_count < 50:
                param_grid = {
                    'n_estimators': [50, 100, 200],  # 大幅减少树的数量
                    # 更严格限制树深度
                    # More strictly limit tree depth
                    'max_depth': [3, 5, 8],  # 进一步降低最大深度
                    # 大幅增大min_samples_split
                    # Significantly increase min_samples_split
                    'min_samples_split': [10, 15, 20],
                    # 大幅增大min_samples_leaf
                    # Significantly increase min_samples_leaf
                    'min_samples_leaf': [5, 8, 12],
                    'max_features': ['sqrt'],  # 只Usingsqrt选项
                    # 添加最大叶节点数限制
                    # Add max leaf nodes limit
                    'max_leaf_nodes': [30, 50, 100]
                }
            elif 50 <= sample_count < 200:
                param_grid = {
                    'n_estimators': [50, 100, 200],  # 大幅减少树的数量
                    # 更严格限制树深度
                    # More strictly limit tree depth
                    'max_depth': [3, 6, 9],  # 进一步降低最大深度
                    # 大幅增大min_samples_split
                    # Significantly increase min_samples_split
                    'min_samples_split': [12, 16, 20],
                    # 大幅增大min_samples_leaf
                    # Significantly increase min_samples_leaf
                    'min_samples_leaf': [6, 10, 15],
                    'max_features': ['sqrt'],  # 只Usingsqrt选项
                    # 添加最大叶节点数限制
                    # Add max leaf nodes limit
                    'max_leaf_nodes': [50, 100, 150]
                }
            else:
                param_grid = {
                    'n_estimators': [50, 100, 150],  # 进一步减少树的数量
                    # 更严格限制树深度
                    # More strictly limit tree depth
                    'max_depth': [3, 5, 7],  # 进一步降低最大深度
                    # 大幅增大min_samples_split
                    # Significantly increase min_samples_split
                    'min_samples_split': [20, 30, 40],
                    # 大幅增大min_samples_leaf
                    # Significantly increase min_samples_leaf
                    'min_samples_leaf': [10, 15, 20],
                    'max_features': ['sqrt', 'log2'],
                    # 添加最大叶节点数限制
                    # Add max leaf nodes limit
                    'max_leaf_nodes': [50, 100, 150],
                    # 添加bootstrap=False选项来进一步控制过拟合
                    # Add bootstrap=False option to further control overfitting
                    'bootstrap': [False, True]
                }
                
            # 应用用户自定义参数
            # Apply user custom parameters
            if 'rf' in self.model_params:
                for param, value in self.model_params['rf'].items():
                    if param in param_grid:
                        param_grid[param] = [value] if not isinstance(value, list) else value
                        
            return RandomForestRegressor(random_state=42, n_jobs=-1), param_grid
            
        elif model_type == 'rr_blup':  # RR-BLUP
            param_grid = {
                'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]
            }
            return RRBLUPRegressor(), param_grid
            
        elif model_type == 'gblup':  # GBLUP
            param_grid = {
                'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]
            }
            return GBLUPRegressor(), param_grid
            
        elif model_type == 'xgboost':  # XGBoost
            # 调整参数网格，提高Model拟合能力
            # Adjust parameter grid to improve model fitting capability
            if sample_count < 50:
                param_grid = {
                    'n_estimators': [50, 200],  # 减少树数量防止过拟合
                    'max_depth': [2, 4],  # 降低树深度减少复杂度
                    'learning_rate': [0.01, 0.03],  # 降低学习率
                    'subsample': [0.6, 0.7],  # 减少采样比例增强正则化
                    'colsample_bytree': [0.6, 0.7],
                    'reg_alpha': [1.0, 5.0],  # 增加L1正则化强度
                    'reg_lambda': [100, 500],  # 增加L2正则化强度
                    'gamma': [0.5, 1.5],  # 增加gamma惩罚
                    'min_child_weight': [5, 10]  # 增加叶节点权重限制
                }
            elif 50 <= sample_count < 200:
                param_grid = {
                    'n_estimators': [100, 200],  # 减少树数量防止过拟合
                    'max_depth': [3, 5],  # 降低树深度减少复杂度
                    'learning_rate': [0.01, 0.03],  # 降低学习率
                    'subsample': [0.6, 0.7],  # 减少采样比例增强正则化
                    'colsample_bytree': [0.6, 0.7],
                    'reg_alpha': [0.1, 1.0],  # 增加L1正则化强度
                    'reg_lambda': [100, 300],  # 增加L2正则化强度
                    'gamma': [0.3, 0.8],  # 增加gamma惩罚
                    'min_child_weight': [3, 8]  # 增加叶节点权重限制
                }
            else:
                param_grid = {
                    'n_estimators': [100, 250],  # 减少树数量降低Model复杂度
                    'max_depth': [2, 6],  # 降低树深度减少Model对训练 data的记忆
                    'learning_rate': [0.05, 0.04],  # 降低学习率让Model学习更加平缓
                    'subsample': [0.4, 0.5],  # 减少采样比例增加随机性
                    'colsample_bytree': [0.4, 0.5],
                    'reg_alpha': [4.0, 10.0],  # 增加L1正则化强度
                    'reg_lambda': [300, 1000],  # 增加L2正则化强度
                    'gamma': [0.4, 1.2],  # 增加gamma惩罚
                    'min_child_weight': [5, 10]  # 增加叶节点权重限制
                }
            
            # 应用用户自定义参数
            # Apply user custom parameters
            if hasattr(self, 'model_params') and 'xgb' in self.model_params:
                for param, value in self.model_params['xgb'].items():
                    if param in param_grid:
                        param_grid[param] = [value] if not isinstance(value, list) else value
                        
            return xgb.XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=-1), param_grid
            
        elif model_type == 'lightgbm':  # LightGBM
            if sample_count < 50:
                param_grid = {
                    'n_estimators': [100, 200],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1],
                    'num_leaves': [31, 63],
                    'subsample': [0.8, 1.0],
                    'colsample_bytree': [0.8, 1.0]
                }
            elif 50 <= sample_count < 200:
                param_grid = {
                    'n_estimators': [200, 300, 400],
                    'max_depth': [3, 5, 7, 9],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'num_leaves': [31, 63, 127],
                    'subsample': [0.7, 0.8, 1.0],
                    'colsample_bytree': [0.7, 0.8, 1.0]
                }
            elif sample_count < 1000:
                param_grid = {
                    'n_estimators': [300, 500, 700],
                    'max_depth': [5, 7, 9, 11],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'num_leaves': [31, 63, 127, 255],
                    'subsample': [0.6, 0.7, 0.8],
                    'colsample_bytree': [0.6, 0.7, 0.8]
                }
            else:  # Sample Count大于等于1000的大样本集
                param_grid = {
                    'n_estimators': [500, 1000, 1500],
                    'max_depth': [8, 10, 12, 15],
                    'learning_rate': [0.01, 0.02, 0.05],
                    'num_leaves': [63, 127, 255, 511],
                    'subsample': [0.7, 0.8, 0.9],
                    'colsample_bytree': [0.7, 0.8, 0.9],
                    'reg_alpha': [0.1, 1.0, 10.0],
                    'reg_lambda': [0.1, 1.0, 10.0]
                }
                
            # 应用用户自定义参数
            # Apply user custom parameters
            if hasattr(self, 'model_params') and 'lgb' in self.model_params:
                for param, value in self.model_params['lgb'].items():
                    if param in param_grid:
                        param_grid[param] = [value] if not isinstance(value, list) else value
                        
            # 添加verbose=-1参数来抑制LightGBM的Warning消息
            # Add verbose=-1 parameter to suppress LightGBM warning messages
            return lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1), param_grid
            
        elif model_type == 'transformer':  # TransformerModel
            if TF_AVAILABLE:
                # 对于TensorFlow实现的TransformerModel，Using极简参数网格以避免内存溢出和超时
                # For TensorFlow Transformer, use minimal parameter grid to avoid OOM and timeout
                param_grid = {
                    'num_heads': [1],  # 仅1个注意力头
                    'num_layers': [1],  # only 1 layer
                    'd_model': [16],    # 极小d_model
                    'd_ff': [64],       # 极小Feed-forward network
                    'dropout_rate': [0.1],
                    'learning_rate': [0.001],
                    'batch_size': [64]  # 更大批大小减少训练时间
                }
                return TransformerRegressor(epochs=20, debug_mode=False), param_grid  # 大幅减少训练轮，关闭调试模式
            elif CUSTOM_TRANSFORMER_AVAILABLE:
                # 对于自定义实现的TransformerModel，Using极简参数网格
                # For custom-implemented Transformer model, use minimal parameter grid
                param_grid = {
                    'num_heads': [1],  # 仅1个注意力头
                    'num_layers': [1],  # only 1 layer
                    'd_model': [16],    # 极小d_model
                    'd_ff': [64],       # 极小Feed-forward network
                    'dropout_rate': [0.1],
                    'learning_rate': [0.001]
                }
                return CustomTransformerRegressor(epochs=20, debug_mode=False), param_grid  # Using更少的训练轮
            else:
                # 两种实现都不可用，记录日志并Using默认Model
                # Both implementations unavailable, log warning and use default model
                self._log(f"Warning: Transformer model not available, will use default model rf")
                # Using默认Modelrf
                # Use default model rf
                param_grid = {
                    'n_estimators': [100, 200],
                    'max_depth': [5, 10],
                    'min_samples_split': [5, 10],
                    'min_samples_leaf': [2, 5]
                }
                return RandomForestRegressor(random_state=42, n_jobs=-1), param_grid
            
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def perform_repeated_kfold_cv(self, model, X, y, model_type=None):
        """Perform repeated K-fold CV and return average performance metrics, optimize memory usage"""
        """Perform repeated K-fold CV and return average performance metrics, optimize memory usage"""
        # Using全局参数定义的最终交叉验证-fold数
        # Use final CV folds defined by global parameters
        k = min(self.final_cv_folds, len(X))
        if k != self.final_cv_folds:
            self._log(f"  Warning: Sample count ({len(X)}) insufficient for {self.final_cv_folds}-fold CV, auto-adjusted to {k}-fold")
        
        # 优化：减少Repeat 数，特别是对于大样本
        # Optimization: reduce repeats, especially for large samples
        if len(X) > 1000:  # 大样本时减少Repeat 数
            repeats = min(self.repeat_cv_times, 5)  # 最多5Repeat 
        else:
            repeats = min(self.repeat_cv_times, 20)  # 小样本时最多20Repeat 
        
        if repeats != self.repeat_cv_times:
            self._log(f"  Warning: CV repeat count adjusted to {repeats} (optimized based on sample size)")
        
        # 优化：Using更紧凑的 data结构存储结果
        # Optimization: use more compact data structure to store results
        r2_scores = np.zeros(repeats * k)
        mae_scores = np.zeros(repeats * k)
        rmse_scores = np.zeros(repeats * k)
        fold_results = []
        
        result_idx = 0
        for repeat in range(repeats):
            self._log(f"  Repeat {repeat+1}/{repeats}")
            kf = KFold(n_splits=k, shuffle=True, random_state=42 + repeat)  # 每Repeat Using不同随机状态
            
            for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                y_pred = None
                
                try:
                    # 特殊处理GBLUP模型
                    # Special handling for GBLUP model
                    if model_type == 'gblup':
                        # GBLUP需要原始 data和设置训练 data
                        # GBLUP requires original data and setting training data
                        model_copy = GBLUPRegressor(alpha=model.alpha)
                        model_copy.fit(X_train, y_train)
                        model_copy.set_train_data(X_train)
                        y_pred = model_copy.predict(X_val)
                    else:
                        # 其他Model常规训练和Predict
                        # Regular training and prediction for other models
                        model_copy = clone(model)
                        model_copy.fit(X_train, y_train)
                        y_pred = model_copy.predict(X_val)
                    
                    # 计算性能指标
                    # Calculate performance metrics
                    r2 = r2_score(y_val, y_pred)
                    mae = mean_absolute_error(y_val, y_pred)
                    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                    
                    r2_scores[result_idx] = r2
                    mae_scores[result_idx] = mae
                    rmse_scores[result_idx] = rmse
                    result_idx += 1
                    
                    fold_results.append({
                        'repeat': repeat + 1,
                        'fold': fold,
                        'r2': r2,
                        'mae': mae,
                        'rmse': rmse
                    })
                    
                    self._log(f"    -fold {fold}/{k} - R²: {r2:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}")
                finally:
                    # 优化：及时清理内存
                    # Optimization: timely memory cleanup
                    del X_train, X_val, y_train, y_val
                    if 'model_copy' in locals():
                        del model_copy
                    if y_pred is not None:
                        del y_pred
                    import gc
                    gc.collect()
        
        # 计算平均Value，只Using实际填充的 data
        # Calculate average, only use actually filled data
        r2_scores = r2_scores[:result_idx]
        mae_scores = mae_scores[:result_idx]
        rmse_scores = rmse_scores[:result_idx]
        
        mean_r2 = np.mean(r2_scores)
        mean_mae = np.mean(mae_scores)
        mean_rmse = np.mean(rmse_scores)
        
        self._log(f"\n  {repeats}Repeat {k}-fold CV average performance:")
        self._log(f"  Mean R²: {mean_r2:.4f} (±{np.std(r2_scores):.4f})")
        self._log(f"  Mean MAE: {mean_mae:.4f} (±{np.std(mae_scores):.4f})")
        self._log(f"  Mean RMSE: {mean_rmse:.4f} (±{np.std(rmse_scores):.4f})")
        
        return {
            'fold_results': fold_results,
            'mean_r2': mean_r2,
            'mean_mae': mean_mae,
            'mean_rmse': mean_rmse,
            'std_r2': np.std(r2_scores),
            'std_mae': np.std(mae_scores),
            'std_rmse': np.std(rmse_scores),
            'repeats': repeats,
            'folds': k
        }
    
    def train_model_for_trait(self, trait, model_type):
        """为特定表型和ModelType训练模型，支持基因型+环境因子合并 data"""
        """Train model for specific trait and model type, supporting genotype + env factor merged data"""
        self._log(f"\n" + "-"*50)
        self._log(f"3. 为Trait {trait} model for trait {model_type} model")
        self._log(f"    Using {'Phenotype+Genotype+环境因子' if self.env_data is not None else 'Phenotype+Genotype'} data")
        self._log("-"*50)
        
        # 初始样本集（全部有效样本)
        # Initial sample set (all valid samples)
        data_source = self.full_merged_data if self.env_data is not None else self.merged_data
        initial_samples = data_source.dropna(subset=[trait])['sample_id'].tolist()
        initial_count = len(initial_samples)
        current_samples = initial_samples.copy()
        best_r2 = -np.inf
        best_model = None
        iteration_history = []  # 记录迭代历史
        
        # 计算最大允许删除的Sample Count（Using全局参数)
        # Calculate max allowed samples to remove (using global parameters)
        max_allowed_removed = int(initial_count * self.max_total_outlier_ratio)
        self._log(f"  Initial valid samples: {initial_count}")
        self._log(f"  Max allowed removals: {max_allowed_removed} (not exceeding {self.max_total_outlier_ratio*100}%)")
        
        # 创建表型和Model专用目录
        # Create trait- and model-specific directories
        trait_dir = os.path.join(self.models_dir, trait)
        model_dir = os.path.join(trait_dir, model_type)
        os.makedirs(model_dir, exist_ok=True)
        
        # 迭代清洗样本（Using全局参数控制最大迭代数)
        # Iteratively clean samples (using global parameters to control max iterations)
        for i in range(self.max_iterations + 1):  # +1是为了包含初始Model
            self._log(f"\n===== 迭代 {i}/{self.max_iterations} =====")
            current_count = len(current_samples)
            removed_count = initial_count - current_count
            removed_ratio = removed_count / initial_count * 100
            self._log(f"  Current samples: {current_count},  Removed: {removed_count} ({removed_ratio:.1f}%)")
            
            # 检查是否已达到删除上限
            # Check if deletion limit has been reached
            if removed_count >= max_allowed_removed:
                self._log(f"  Reached max removal limit ({max_allowed_removed}), stopping iteration")
                break
            
            # 准备当前样本集的 data
            data = self.prepare_trait_data(trait, current_samples)
            if not data:
                if i == 0:  # 初始迭代就失败
                    return False
                break  # 后续迭代失败则停止，Using之前的最佳Model
            
            # 提取 data组件
            # Extract data components
            X_train, X_val, y_train, y_val = data['X_train'], data['X_val'], data['y_train'], data['y_val']
            X_original = data['X_original']  # 原始 data
            train_ids, val_ids = data['train_ids'], data['val_ids']  # 现在是DataFrame
            scaler, valid_features = data['scaler'], data['valid_features']
            
            self._log(f"  Training samples: {len(X_train)},  Validation samples: {len(X_val)}")
            self._log(f"  Valid features: {len(valid_features)} {'(includes env factors)' if data['has_env_data'] else ''}")
            
            # 获取Model和参数网格
            # Get model and parameter grid
            model, param_grid = self.get_model(model_type, len(X_train))
            
            # 交叉验证-fold数：根据样本大小选择（Using全局参数)
            # CV folds: select based on sample size (using global parameters)
            cv_folds = self.cv_folds_small if len(X_train) < 50 else self.cv_folds_large
            # 确保-fold数不超过Sample Count，并且至少为2（GridSearchCV要求)
            # Ensure folds <= sample count and at least 2 (GridSearchCV requirement)
            cv_folds = min(max(cv_folds, 2), len(X_train))  # 确保-fold数在[2, len(X_train)]范围内
            if cv_folds != (self.cv_folds_small if len(X_train) < 50 else self.cv_folds_large):
                self._log(f"  Warning: Training samples ({len(X_train)}) insufficient for {cv_folds}-fold或-fold数小于2，参数搜索调整为{cv_folds}-fold")
            
            # 对于GBLUP，我们使用原始未标准化的 data
            # For GBLUP, use original unstandardized data
            if model_type == 'gblup':
                # Using布尔掩码选择训练样本，避免索引越界
                # Use boolean mask to select training samples, avoid index out of bounds
                train_mask = X_original.index.isin(train_ids.index)
                train_data = X_original[train_mask]
                
                # 确保训练 data vs y_train长度匹配
                # Ensure training data matches y_train length
                if len(train_data) != len(y_train):
                    self._log(f"  Warning：训练 data vs 目标变量长度不匹配，调整样本选择")
                    # 找到交集索引
                    # Find intersection index
                    common_index = train_ids.index.intersection(X_original.index)
                    train_data = X_original.loc[common_index]
                    y_train = y_train.loc[common_index]
                
                grid_search = GridSearchCV(
                    estimator=model,
                    param_grid=param_grid,
                    cv=cv_folds,  # 使用自定义-fold数
                    scoring='r2',
                    n_jobs=-1,
                    verbose=0
                )
                grid_search.fit(train_data, y_train)
            else:
                # Parameter grid search
                self._log(f"  Performing parameter grid search...")
                # 对于transformerModel，Using单线程避免冲突，其他ModelUsing多线程
                # Use single thread for transformer, multi-threaded for other models
                n_jobs = 1 if model_type == 'transformer' else -1
                grid_search = GridSearchCV(
                    estimator=model,
                    param_grid=param_grid,
                    cv=cv_folds,  # 使用自定义-fold数
                    scoring='r2',
                    n_jobs=n_jobs,  # 非transformerModelUsing所有CPU核心
                    verbose=0
                )
                grid_search.fit(X_train, y_train)
                
                # Clean memory after training
                import gc
                gc.collect()
            
            best_estimator = grid_search.best_estimator_
            
            # 对于GBLUP，需要设置训练 data用于后续Predict
            # For GBLUP, need to set training data for subsequent predictions
            if model_type == 'gblup':
                best_estimator.set_train_data(train_data)
            
            # 评估Model - Validation Set性能
            # Evaluate model - validation set performance
            if model_type == 'gblup':
                # Using掩码选择验证 data
                # Use mask to select validation data
                val_mask = X_original.index.isin(val_ids.index)
                val_data = X_original[val_mask]
                
                # 确保验证 data vs y_val长度匹配
                # Ensure validation data matches y_val length
                if len(val_data) != len(y_val):
                    self._log(f"  Warning：验证 data vs 目标变量长度不匹配，调整样本选择")
                    common_val_index = val_ids.index.intersection(X_original.index)
                    val_data = X_original.loc[common_val_index]
                    y_val = y_val.loc[common_val_index]
                
                y_pred_val = best_estimator.predict(val_data)
                
                # 计算Training Set性能
                # Calculate training set performance
                y_pred_train = best_estimator.predict(train_data)
            else:
                y_pred_val = best_estimator.predict(X_val)
                
                # 计算Training Set性能
                # Calculate training set performance
                y_pred_train = best_estimator.predict(X_train)
                
            # 计算Validation Set性能
            # Calculate validation set performance
            val_r2 = r2_score(y_val, y_pred_val)
            val_mae = mean_absolute_error(y_val, y_pred_val)
            val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
            
            # 计算Training Set性能
            # Calculate training set performance
            train_r2 = r2_score(y_train, y_pred_train)
            train_mae = mean_absolute_error(y_train, y_pred_train)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            
            # 计算过拟合指标
            # Calculate overfitting metrics
            r2_diff = train_r2 - val_r2  # 正Value越大表示过拟合越严重
            mae_ratio = val_mae / train_mae if train_mae > 0 else np.inf  # >1表示验证误差比训练误差大
            rmse_ratio = val_rmse / train_rmse if train_rmse > 0 else np.inf  # >1表示验证误差比训练误差大
            
            # 判断过拟合程度
            # Determine overfitting level
            overfit_level = "No significant overfitting" if r2_diff < 0.1 else "Slight overfitting" if r2_diff < 0.3 else "Significant overfitting"
            
            # 输出性能对比
            self._log(f"  Training set performance: R²={train_r2:.4f}, MAE={train_mae:.4f}, RMSE={train_rmse:.4f}")
            self._log(f"  Validation set performance: R²={val_r2:.4f}, MAE={val_mae:.4f}, RMSE={val_rmse:.4f}")
            self._log(f"  Overfitting analysis: R² diff={r2_diff:.4f}, , MAE ratio={mae_ratio:.2f}, , RMSE ratio={rmse_ratio:.2f} - {overfit_level}")
            
            # UsingValidation Set性能作为Model评估指标
            # Use validation set performance as model evaluation metric
            r2, mae, rmse = val_r2, val_mae, val_rmse
            iteration_history.append({
                'iteration': i,
                'sample_count': current_count,
                'removed_count': removed_count,
                'removed_ratio': removed_ratio,
                'train_r2': train_r2,
                'train_mae': train_mae,
                'train_rmse': train_rmse,
                'val_r2': r2,
                'val_mae': mae,
                'val_rmse': rmse,
                'r2_diff': r2_diff,
                'overfit_level': overfit_level
            })
            
            # 保存迭代历史
            # Save iteration history
            history_df = pd.DataFrame(iteration_history)
            history_df.to_csv(os.path.join(model_dir, "iteration_optimization_history.csv"), index=False)
            
            # 绘制误差Distribution
            # Plot error distribution
            residuals = y_val - y_pred_val  # 修正变量名
            plt.figure(figsize=(10, 6))
            sns.histplot(residuals, kde=True)
            plt.axvline(x=0, color='r', linestyle='--')
            plt.title(f'{model_type} 迭代{i} - Predict残差Distribution (R²={r2:.4f})')
            plt.xlabel('残差 (真实Value-Predicted Value)')
            plt.ylabel('Frequency')
            plt.savefig(os.path.join(model_dir, f'iteration{i}_residual_distribution.png'), dpi=300)
            plt.close()
            
            # 添加过拟合可视化：Training SetvsValidation Set性能对比
            # Add overfitting visualization: training vs validation performance comparison
            plt.figure(figsize=(12, 6))
            metrics = ['R²', 'MAE', 'RMSE']
            train_values = [train_r2, train_mae, train_rmse]
            val_values = [val_r2, val_mae, val_rmse]
            
            x = np.arange(len(metrics))
            width = 0.35
            
            plt.bar(x - width/2, train_values, width, label='Training Set')
            plt.bar(x + width/2, val_values, width, label='Validation Set')
            plt.xticks(x, metrics)
            plt.title(f'{model_type} 迭代{i} - Training SetvsValidation Set性能对比')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(model_dir, f'iteration{i}_train_val_comparison.png'), dpi=300)
            plt.close()
            
            # 添加过拟合指标可视化：R² Diff、MAE Ratio、RMSE Ratio
            # Add overfitting metric visualization: R2 diff, MAE ratio, RMSE ratio
            plt.figure(figsize=(10, 6))
            overfit_metrics = ['R² Diff', 'MAE Ratio', 'RMSE Ratio']
            values = [r2_diff, mae_ratio, rmse_ratio]
            
            colors = ['red' if v > 0.1 else 'orange' if v > 0.05 else 'green' for v in values[:1]]
            colors.extend(['red' if v > 1.5 else 'orange' if v > 1.2 else 'green' for v in values[1:]])
            
            bars = plt.bar(overfit_metrics, values, color=colors)
            plt.title(f'{model_type} 迭代{i} - Overfitting Metrics Analysis')
            plt.grid(True, alpha=0.3, axis='y')
            
            # 添加阈Value参考线
            # Add threshold reference lines
            plt.axhline(y=0.1, color='gray', linestyle='--', alpha=0.7)  # R² Diff阈Value
            plt.axhline(y=1.2, color='gray', linestyle='--', alpha=0.7)  # MAE/RMSE Ratio阈Value
            
            # 添加文本标签
            # Add text labels
            for bar, value in zip(bars, values):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                        f'{value:.4f}' if bar.get_x() == 0 else f'{value:.2f}',
                        ha='center', va='bottom')
            
            plt.savefig(os.path.join(model_dir, f'iteration{i}_overfitting_metrics.png'), dpi=300)
            plt.close()
            
            # 计算综合评分：同时考虑性能和过拟合程度
            # Calculate composite score: consider both performance and overfitting degree
            # 基础R²得分
            # Base R2 score
            r2_score_val = r2
            
            # overfitting penalty因子（基于R² Diff、MAE Ratio和RMSE Ratio)
            # Overfitting penalty factor (based on R2 diff, MAE ratio, and RMSE ratio)
            # R² Diff惩罚：大幅增加惩罚力度，最大惩罚0.4
            # R2 diff penalty: significantly increase penalty strength, max penalty 0.4
            r2_diff_penalty = min(r2_diff * 0.5, 0.4)
            # MAE Ratio惩罚：比率>1.1时惩罚，大幅增加惩罚系数，最大惩罚0.3
            # MAE ratio penalty: start at ratio>1.1, max penalty 0.3
            mae_ratio_penalty = max(0, (mae_ratio - 1.1) * 0.3) if mae_ratio > 1.1 else 0
            mae_ratio_penalty = min(mae_ratio_penalty, 0.3)
            # RMSE Ratio惩罚：比率>1.1时惩罚，大幅增加惩罚系数，最大惩罚0.3
            # RMSE ratio penalty: start at ratio>1.1, max penalty 0.3
            rmse_ratio_penalty = max(0, (rmse_ratio - 1.1) * 0.3) if rmse_ratio > 1.1 else 0
            rmse_ratio_penalty = min(rmse_ratio_penalty, 0.3)
            
            # 特殊处理RF和XGBoostModel：如果出现过拟合，增加额外的树深度和分枝数惩罚
            # Special handling for RF and XGBoost: add extra tree depth and branching penalty
            tree_depth_penalty = 0
            if (model_type == 'rf' or model_type == 'xgboost') and r2_diff > 0.1:
                # 获取当前最佳Model的参数
                # Get current best model parameters
                best_params = best_estimator.get_params()
                
                # 对于随机森林，惩罚过大的树深度和过小的min_samples参数
                # For Random Forest, penalize excessive tree depth and too-small min_samples
                if model_type == 'rf':
                    # 极端增加对过深树的惩罚
                    # Extremely increase penalty for overly deep trees
                    if best_params.get('max_depth') is not None:
                        # 树越深惩罚越大，从更小的深度惩罚
                        # Deeper trees incur larger penalties, starting from smaller depths
                        depth = best_params.get('max_depth')
                        if depth > 8:
                            tree_depth_penalty += 0.08 * (depth - 8)  # 大幅增加线性惩罚系数
                            tree_depth_penalty = min(tree_depth_penalty, 0.5)  # 增加最大惩罚上限
                    # 极端增加对过小min_samples_split的惩罚
                    # Extremely increase penalty for too-small min_samples_split
                    if best_params.get('min_samples_split') < 15:
                        split_penalty = (15 - best_params.get('min_samples_split')) * 0.07
                        tree_depth_penalty += split_penalty
                    # 极端增加对过小min_samples_leaf的惩罚
                    # Extremely increase penalty for too-small min_samples_leaf
                    if best_params.get('min_samples_leaf') < 6:
                        leaf_penalty = (6 - best_params.get('min_samples_leaf')) * 0.1
                        tree_depth_penalty += leaf_penalty
                    # 惩罚叶节点数过多，从更低阈Value惩罚
                    # Penalize excessive leaf nodes, starting from a lower threshold
                    if 'max_leaf_nodes' in best_params and best_params.get('max_leaf_nodes') is not None:
                        if best_params.get('max_leaf_nodes') > 150:
                            tree_depth_penalty += 0.1
                        if best_params.get('max_leaf_nodes') > 250:
                            tree_depth_penalty += 0.1  # 双重惩罚
                    # 惩罚bootstrap为True（Usingbootstrap=True容易过拟合)
                    # Penalize bootstrap=True (tends to overfit)
                    if 'bootstrap' in best_params and best_params.get('bootstrap'):
                        tree_depth_penalty += 0.1
                
                # 对于XGBoost，惩罚过大的树深度和不足的正则化
                # For XGBoost, penalize excessive tree depth and insufficient regularization
                elif model_type == 'xgboost':
                    # 极端惩罚过大的树深度，从极小的深度惩罚
                    # Extremely penalize excessive tree depth, starting from very small depths
                    depth = best_params.get('max_depth', 6)
                    if depth > 2:
                        tree_depth_penalty += 0.2 * (depth - 2)  # 更强的线性惩罚
                        tree_depth_penalty = min(tree_depth_penalty, 0.8)  # 更高的最大惩罚上限
                    # 惩罚过大的subsample
                    # Penalize excessive subsample
                    if best_params.get('subsample', 1.0) > 0.5:
                        tree_depth_penalty += 0.15  # 更严厉的惩罚
                    # 惩罚过大的colsample_bytree
                    # Penalize excessive colsample_bytree
                    if best_params.get('colsample_bytree', 1.0) > 0.5:
                        tree_depth_penalty += 0.15  # 更严厉的惩罚
                    # 惩罚过小的正则化参数
                    # Penalize too-small regularization parameters
                    if best_params.get('reg_alpha', 0) < 1.0:
                        tree_depth_penalty += 0.1  # 更严厉的L1正则化惩罚
                    if best_params.get('reg_lambda', 1) < 100:
                        tree_depth_penalty += 0.1  # 更严厉的L2正则化惩罚
                    # 惩罚过小的gamma参数
                    if best_params.get('gamma', 0) < 1.0:
                        tree_depth_penalty += 0.1  # 更严厉的gamma惩罚
                    # 惩罚过小的min_child_weight
                    if best_params.get('min_child_weight', 1) < 5:
                        tree_depth_penalty += 0.1  # 对min_child_weight过小进行惩罚
                    # 惩罚过多的树数量
                    # Penalize excessive number of trees
                    if best_params.get('n_estimators', 100) > 100:
                        tree_depth_penalty += 0.15  # 对树数量过多进行更严厉的惩罚
                    # 惩罚过大的学习率
                    # Penalize excessive learning rate
                    if best_params.get('learning_rate', 0.3) > 0.005:
                        tree_depth_penalty += 0.1  # 对学习率过大进行惩罚
            
            # 综合评分 = R² - overfitting penalty - 树深度惩罚
            # Composite score = R2 - overfitting penalty - tree depth penalty
            combined_score = r2_score_val - r2_diff_penalty - mae_ratio_penalty - rmse_ratio_penalty - tree_depth_penalty
            
            # 更新最佳Model：Using综合评分，而不仅仅是R²
            # Update best model: use composite score instead of just R2
            if combined_score > best_r2:  # 注意：这里best_r2变量名保持不变，但实际存储综合评分
                best_r2 = combined_score
                self._log(f"  Composite score improved to {combined_score:.4f} (R²={r2:.4f}, , overfitting penalty={r2_diff_penalty + mae_ratio_penalty + rmse_ratio_penalty:.4f})")
                best_model = {
                    'model': best_estimator,
                    'scaler': scaler,
                    'valid_features': valid_features,  # 原先是valid_loci，现在包括环境因子
                    'train_r2': train_r2,
                    'train_mae': train_mae,
                    'train_rmse': train_rmse,
                    'val_r2': r2,
                    'val_mae': mae,
                    'val_rmse': rmse,
                    'r2_diff': r2_diff,
                    'mae_ratio': mae_ratio,
                    'rmse_ratio': rmse_ratio,
                    'overfit_level': overfit_level,
                    'sample_count': current_count,
                    'removed_count': removed_count,
                    'iteration': i,
                    'has_env_data': data['has_env_data']  # 记录是否Using了环境因子
                }
                # 日志中记录更详细的Model选择Info
                # Log more detailed model selection information
                if 'iteration' not in locals():
                    i = 0
                self._log(f"  Updated best model (R²={r2:.4f}, , R² diff={r2_diff:.4f}, , MAE ratio={mae_ratio:.2f}, , RMSE ratio={rmse_ratio:.2f})")
                
                # 保存当前最佳Model
                # Save current best model
                joblib.dump(best_estimator, os.path.join(model_dir, "best_model.pkl"))
                joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
                with open(os.path.join(model_dir, "valid_features.json"), 'w') as f:
                    json.dump(valid_features, f)
                
                # 保存环境因子相关Info（如果Using了环境因子)
                # Save environmental factor related info (if used)
                if data['has_env_data']:
                    joblib.dump(self.env_scaler, os.path.join(model_dir, "env_scaler.pkl"))
                    env_feature_cols = [col for col in self.env_data.columns if col != 'sample_id']
                    with open(os.path.join(model_dir, "env_features.json"), 'w') as f:
                        json.dump(env_feature_cols, f)
                
                # 对于需要训练 data的Model，保存训练 data
                # For models that need training data, save training data
                if model_type == 'gblup':
                    joblib.dump(train_data, os.path.join(model_dir, "train_data.pkl"))
                
                # 保存当前保留的样本
                # Save currently retained samples
                if trait not in self.retained_samples:
                    self.retained_samples[trait] = {}
                self.retained_samples[trait][model_type] = current_samples
                pd.DataFrame({'sample_id': current_samples}).to_csv(
                    os.path.join(model_dir, "retained_samples.csv"), index=False
                )
            
            # 如果是最后一迭代，停止
            # If it's the last iteration, stop
            if i == self.max_iterations:
                break
            
            # 计算所有样本的Predict误差（包括Training Set和Validation Set)
            # Calculate prediction errors for all samples (including training and validation)
            all_X = np.vstack([X_train, X_val])
            # 保持all_y为pandas SeriesType
            # Keep all_y as pandas Series
            if isinstance(y_train, pd.Series) and isinstance(y_val, pd.Series):
                all_y = pd.concat([y_train, y_val], ignore_index=True)
            else:
                all_y = pd.Series(np.hstack([y_train, y_val]))
            # 合并Sample ID DataFrame
            # Merge sample ID DataFrames
            all_ids = pd.concat([train_ids, val_ids], ignore_index=True)
            
            if model_type == 'gblup':
                # Using掩码选择所有 data
                # Use mask to select all data
                all_mask = X_original.index.isin(all_ids.index)
                all_data = X_original[all_mask]
                
                # 确保 data vs 目标变量长度匹配
                # Ensure data matches target variable length
                if len(all_data) != len(all_y):
                    self._log(f"  Warning：全量 data vs 目标变量长度不匹配，调整样本选择")
                    common_all_index = all_ids.index.intersection(X_original.index)
                    all_data = X_original.loc[common_all_index]
                    all_y = all_y.loc[common_all_index]
                
                all_pred = best_estimator.predict(all_data)
            else:
                all_pred = best_estimator.predict(all_X)
                
            all_residuals = np.abs(all_y - all_pred)  # Using绝对残差作为异常Value判断依据
            
            # 计算本可删除的最大Sample Count（Using全局参数控制比例)
            # Calculate max samples to remove this iteration (using global parameter ratio)
            remaining_allowed = max_allowed_removed - removed_count
            n_outliers = min(
                max(1, int(len(all_residuals) * self.outlier_ratio)),  # 按比例计算
                remaining_allowed  # 不超过剩余允许删除量
            )
            
            if n_outliers <= 0:
                self._log(f"  已无可用删除配额，stopping iteration")
                break
            
            # 确定异常Value
            # Determine outliers
            outlier_indices = np.argsort(all_residuals)[-n_outliers:]
            # 从DataFrame中提取异常Sample ID
            # Extract outlier sample IDs from DataFrame
            outlier_ids = all_ids.iloc[outlier_indices]['sample_id'].values
            
            # 保存本轮剔除的样本
            # Save samples removed in this iteration
            outlier_df = pd.DataFrame({
                'sample_id': outlier_ids,
                '真实Value': all_y[outlier_indices],
                'Predicted Value': all_pred[outlier_indices],
                '残差绝对Value': all_residuals[outlier_indices]
            })
            outlier_df.to_csv(os.path.join(self.outlier_dir, f"{trait}_{model_type}_iteration{i}_removed_samples.csv"), index=False)
            self._log(f"  Removed {len(outlier_ids)} outlier samples (remaining quota: {remaining_allowed - n_outliers})")
            
            # 更新样本集（移除异常样本)
            # Update sample set (remove outlier samples)
            current_samples = [id for id in current_samples if id not in outlier_ids]
            
            # 防止样本过少
            # Prevent too few samples
            if len(current_samples) < 20:
                self._log(f"  Sample count < 20, stopping iteration")
                break
        
        # 保存最终ModelInfo
        # Save final model information
        if best_model:
            # 添加Repeat K-fold交叉验证
            # Add repeated K-fold cross-validation
            self._log(f"\n4. Performing {self.repeat_cv_times}Repeat {self.final_cv_folds}-fold交叉验证")
            self._log("-"*50)
            
            # 准备用于交叉验证的 data
            # Prepare data for cross-validation
            if model_type == 'gblup':
                # GBLUPUsing原始 data
                # GBLUP uses original data
                cv_X = data['X_original'].values
            else:
                # 其他ModelUsing标准化 data
                # Other models use standardized data
                cv_X = np.vstack([X_train, X_val])
    
            cv_y = np.hstack([y_train, y_val])
    
            # 执行交叉验证
            # Perform cross-validation
            cv_results = self.perform_repeated_kfold_cv(
                best_estimator, 
                cv_X, 
                cv_y, 
                model_type=model_type
            )
    
            # 保存交叉验证结果
            # Save cross-validation results
            cv_results_df = pd.DataFrame(cv_results['fold_results'])
            cv_results_df.to_csv(os.path.join(model_dir, "kfold_cv_results.csv"), index=False)
    
            # 保存交叉验证汇总统计
            # Save cross-validation summary statistics
            cv_summary = pd.DataFrame({
                '指标': ['R²', 'MAE', 'RMSE'],
                '平均Value': [cv_results['mean_r2'], cv_results['mean_mae'], cv_results['mean_rmse']],
                '标准差': [cv_results['std_r2'], cv_results['std_mae'], cv_results['std_rmse']]
            })
            cv_summary.to_csv(os.path.join(model_dir, "kfold_cv_summary.csv"), index=False)
    
            # 绘制K-fold交叉验证结果图
            # Plot K-fold cross-validation results
            plt.figure(figsize=(12, 8))
    
            # 绘制各-fold性能指标
            # Plot performance metrics per fold
            plt.subplot(2, 2, 1)
            sns.barplot(x='fold', y='r2', hue='repeat', data=cv_results_df)
            plt.axhline(y=cv_results['mean_r2'], color='r', linestyle='--', label=f'平均 R²: {cv_results["mean_r2"]:.4f}')
            plt.title('各-foldR²分数')
            plt.xlabel('-fold数')
            plt.ylabel('R²')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
            plt.subplot(2, 2, 2)
            sns.barplot(x='fold', y='mae', hue='repeat', data=cv_results_df)
            plt.axhline(y=cv_results['mean_mae'], color='r', linestyle='--', label=f'平均 MAE: {cv_results["mean_mae"]:.4f}')
            plt.title('各-foldMAE分数')
            plt.xlabel('-fold数')
            plt.ylabel('MAE')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
            plt.subplot(2, 2, 3)
            sns.barplot(x='fold', y='rmse', hue='repeat', data=cv_results_df)
            plt.axhline(y=cv_results['mean_rmse'], color='r', linestyle='--', label=f'平均 RMSE: {cv_results["mean_rmse"]:.4f}')
            plt.title('各-foldRMSE分数')
            plt.xlabel('-fold数')
            plt.ylabel('RMSE')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
            plt.tight_layout()
            cv_plot_path = os.path.join(model_dir, "kfold_cv_results.png")
            plt.savefig(cv_plot_path, dpi=300)
            plt.close()
            self._log(f"K-fold交叉验证Results saved to: {cv_plot_path}")
            
            # 更新最佳ModelInfo，包含交叉验证结果
            # Update best model info to include CV results
            best_model['cv_results'] = cv_results
            
            if trait not in self.models:
                self.models[trait] = {}
            self.models[trait][model_type] = best_model
            
            if trait not in self.scalers:
                self.scalers[trait] = {}
            self.scalers[trait][model_type] = best_model['scaler']
            
            if trait not in self.valid_loci:
                self.valid_loci[trait] = {}
            self.valid_loci[trait][model_type] = best_model['valid_features']
            
            # 对于需要训练 data的Model，保存训练 data引用
            # For models that need training data, save training data reference
            if model_type == 'gblup':
                if trait not in self.train_data:
                    self.train_data[trait] = {}
                self.train_data[trait][model_type] = os.path.join(model_dir, "train_data.pkl")
            
            # 记录最终性能
            # Record final performance
            self._log(f"\n===== Final Model Performance =====")
            self._log(f"  Trait {trait} ({model_type}): R²={best_model['val_r2']:.4f}, MAE={best_model['val_mae']:.4f}, RMSE={best_model['val_rmse']:.4f}")
            self._log(f"  CV mean performance: R²={cv_results['mean_r2']:.4f}, MAE={cv_results['mean_mae']:.4f}, RMSE={cv_results['mean_rmse']:.4f}")
            self._log(f"  Final retained samples: {best_model['sample_count']}")
            self._log(f"  Total removed samples: {best_model['removed_count']} ({best_model['removed_count']/initial_count*100:.1f}%)")
            self._log(f"  最佳迭代数: {best_model['iteration']}")
            
            # 绘制R²和删除样本比例变化图
            # Plot R2 and removal ratio change over iterations
            plt.figure(figsize=(12, 6))
            x = [h['iteration'] for h in iteration_history]
            
            ax1 = plt.subplot(1, 2, 1)
            ax1.plot(x, [h['val_r2'] for h in iteration_history], 'o-', color='#2E86AB')
            ax1.set_title(f'{model_type} 迭代过程中Validation SetR²变化')
            ax1.set_xlabel('迭代数')
            ax1.set_ylabel('R² Value')
            
            ax2 = plt.subplot(1, 2, 2)
            ax2.plot(x, [h['removed_ratio'] for h in iteration_history], 'o-', color='#E74C3C')
            ax2.axhline(y=self.max_total_outlier_ratio*100, color='r', linestyle='--', label=f'Max Limit ({self.max_total_outlier_ratio*100}%)')
            ax2.set_title('Removal Ratio During Iterations')
            ax2.set_xlabel('迭代数')
            ax2.set_ylabel('Removal Ratio (%)')
            ax2.legend()
            
            plt.tight_layout()
            plt.savefig(os.path.join(model_dir, 'iteration_performance_change.png'), dpi=300)
            plt.close()
            
            return True
        else:
            self._log(f"  Failed to train a valid model")
            return False
    
    def train_all_models(self):
        """训练所有指定的表型和Model"""
        """Train all specified traits and models"""
        self._log("\n" + "="*50)
        self._log("3. Start Training All Traits and Models")
        self._log(f"Using{'Phenotype+Genotype+环境因子' if self.env_data is not None else 'Phenotype+Genotype'} data")
        self._log("="*50)
        
        results = []
        for trait in self.traits:
            for model_type in self.models_to_use:
                success = self.train_model_for_trait(trait, model_type)
                if success and trait in self.models and model_type in self.models[trait]:
                    model_info = self.models[trait][model_type]
                    cv_results = model_info.get('cv_results', {})
                    results.append({
                        'trait': trait,
                        'model': model_type,
                        'r2': model_info['val_r2'],
                        'cv_mean_r2': cv_results.get('mean_r2'),
                        'mae': model_info['val_mae'],
                        'cv_mean_mae': cv_results.get('mean_mae'),
                        'rmse': model_info['val_rmse'],
                        'cv_mean_rmse': cv_results.get('mean_rmse'),
                        'sample_count': model_info['sample_count'],
                        'removed_count': model_info['removed_count'],
                        'feature_count': len(self.valid_loci[trait][model_type]),
                        'has_env_data': model_info['has_env_data'],
                        'status': '成功'
                    })
                else:
                    results.append({
                        'trait': trait,
                        'model': model_type,
                        'r2': None,
                        'cv_mean_r2': None,
                        'mae': None,
                        'cv_mean_mae': None,
                        'rmse': None,
                        'cv_mean_rmse': None,
                        'sample_count': None,
                        'removed_count': None,
                        'feature_count': None,
                        'has_env_data': self.env_data is not None,
                        'status': '失败'
                    })
        
        # 保存所有表型和Model的训练结果
        # Save training results for all traits and models
        results_df = pd.DataFrame(results)
        results_path = os.path.join(self.output_root, "all_model_training_results_summary.csv")
        results_df.to_csv(results_path, index=False)
        self._log(f"\nAll models trained, results summary saved to: {results_path}")
        
        # 打印汇总结果
        # Print summary results
        self._log("\nTraining Results Summary:")
        self._log(results_df[['trait', 'model', 'r2', 'cv_mean_r2', 'sample_count', 'has_env_data', 'status']].to_string(index=False))
        
        # 绘制不同Model性能比较图
        # Plot performance comparison among different models
        for trait in self.traits:
            trait_results = results_df[results_df['trait'] == trait]
            if len(trait_results) == 0:
                continue
                
            plt.figure(figsize=(12, 6))
            x = np.arange(len(trait_results))
            width = 0.35
            
            plt.bar(x - width/2, trait_results['r2'], width, label='测试集R²')
            plt.bar(x + width/2, trait_results['cv_mean_r2'], width, label='交叉验证平均R²')
            
            plt.title(f'{trait} 不同ModelR²性能比较')
            plt.xlabel('Model')
            plt.ylabel('R² Value')
            plt.xticks(x, trait_results['model'])
            plt.ylim(min(-0.1, min(trait_results['r2'].min(), trait_results['cv_mean_r2'].min()) - 0.1), 
                     min(1.0, max(trait_results['r2'].max(), trait_results['cv_mean_r2'].max()) + 0.1))
            plt.axhline(y=0, color='r', linestyle='--', alpha=0.3)
            plt.legend()
            
            # 添加数值标签
            for i, (v1, v2) in enumerate(zip(trait_results['r2'], trait_results['cv_mean_r2'])):
                if not np.isnan(v1):
                    plt.text(i - width/2, v1 + 0.02, f'{v1:.3f}', ha='center', fontsize=8)
                if not np.isnan(v2):
                    plt.text(i + width/2, v2 + 0.02, f'{v2:.3f}', ha='center', fontsize=8)
            
            model_comp_path = os.path.join(self.plots_dir, f'{trait}_model_performance_comparison.png')
            plt.tight_layout()
            plt.savefig(model_comp_path, dpi=300)
            plt.close()
        
        self._log(f"Model performance comparison plots saved to: {self.plots_dir}")
        
        return results_df
    
    def _generate_model_performance_json(self, results_df):
        """根据训练结果Generating model_performance.json文件"""
        """Generate model_performance.json file from training results"""
        # modelType映射
        # Model type mapping
        model_type_map = {
            'rf': 'random_forest',
            'xgboost': 'xgboost',
            'rr_blup': 'ridge',
            'transformer': 'transformer',
            'gblup': 'ridge',
            'lightgbm': 'lightgbm'
        }
        
        # model复杂度预设Value
        # Model complexity preset values
        complexity_map = {
            'rf': 1.2,
            'xgboost': 1.3,
            'rr_blup': 0.8,
            'transformer': 1.5,
            'gblup': 0.7,
            'lightgbm': 1.25
        }
        
        # 遗传多样性性能预设Value（根据Model特性设置)
        # Genetic diversity performance preset values (set based on model characteristics)
        genetic_diversity_map = {
            'rf': {
                'low': 0.65,
                'medium': 0.82,
                'high': 0.72
            },
            'xgboost': {
                'low': 0.75,
                'medium': 0.85,
                'high': 0.88
            },
            'rr_blup': {
                'low': 0.78,
                'medium': 0.70,
                'high': 0.62
            },
            'transformer': {
                'low': 0.70,
                'medium': 0.87,
                'high': 0.92
            },
            'gblup': {
                'low': 0.80,
                'medium': 0.72,
                'high': 0.60
            },
            'lightgbm': {
                'low': 0.73,
                'medium': 0.86,
                'high': 0.85
            }
        }
        
        # 按ModelType计算平均性能指标
        # Calculate average performance metrics by model type
        model_performance = {}
        
        # 获取所有非空结果的Model
        # Get all models with non-null results
        valid_results = results_df.dropna(subset=['r2', 'mae', 'rmse'])
        
        for model_type in valid_results['model'].unique():
            model_results = valid_results[valid_results['model'] == model_type]
            
            # 计算该Model在所有表型上的平均性能
            # Calculate average performance of this model across all traits
            avg_r2 = model_results['r2'].mean()
            avg_mae = model_results['mae'].mean()
            avg_rmse = model_results['rmse'].mean()
            
            # 构建模型 / Build model性能字典
            # Build model performance dictionary
            model_performance[model_type] = {
                'r2': round(avg_r2, 2),
                'mae': round(avg_mae, 2),
                'rmse': round(avg_rmse, 2),
                'model_type': model_type_map.get(model_type, model_type),
                'complexity': complexity_map.get(model_type, 1.0),
                'genetic_diversity_performance': genetic_diversity_map.get(model_type, {
                    'low': 0.7,
                    'medium': 0.8,
                    'high': 0.75
                })
            }
        
        # 保存为JSON文件
        # Save as JSON file
        json_path = os.path.join(self.output_root, "model_performance.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(model_performance, f, indent=2, ensure_ascii=False)
        
        self._log(f"Model performance metrics saved to: {json_path}")
        
    def load_models(self, model_dir):
        """加载已训练的Model，支持环境因子相关Model"""
        """Load trained models, supporting environmental factor-related models"""
        self._log(f"\nLoading model directory: {model_dir}")
        self.user_model_dir = model_dir
        
        # 检查目录是否存在
        # Check if directory exists
        if not os.path.exists(model_dir):
            self._log(f"Error: Model directory {model_dir} does not exist")
            raise ValueError(f"Model directory {model_dir} does not exist")
        
        # 尝试两种可能的Model路径结构
        # Try two possible model path structures
        # 1. model_dir/trait/model_type
        # 2. model_dir/models/trait/model_type (更可能的实际路径结构)
        possible_model_base_paths = [
            model_dir,  # 直接路径
            os.path.join(model_dir, 'models')  # 包含models目录
        ]
        
        # 加载每个表型和Model
        # Load each trait and model
        for trait in self.traits:
            trait_dir_found = None
            
            # 尝试所有可能的路径
            # Try all possible paths
            for base_path in possible_model_base_paths:
                candidate_trait_dir = os.path.join(base_path, trait)
                if os.path.exists(candidate_trait_dir):
                    trait_dir_found = candidate_trait_dir
                    self._log(f"找到Trait {trait} at path: {trait_dir_found}")
                    break
            
            if not trait_dir_found:
                self._log(f"Warning: Trait {trait} model directory does not exist, skipping")
                continue
            
            for model_type in self.models_to_use:
                model_type_dir = os.path.join(trait_dir_found, model_type)
                if not os.path.exists(model_type_dir):
                    self._log(f"Warning: Trait {trait}'s {model_type} model directory does not exist, skipping")
                    continue
                
                # 加载模型 / Load model文件
                # Load model files
                model_path = os.path.join(model_type_dir, "best_model.pkl")
                scaler_path = os.path.join(model_type_dir, "scaler.pkl")
                features_path = os.path.join(model_type_dir, "valid_features.json")
                
                # 环境因子相关文件
                # Environmental factor related files
                env_scaler_path = os.path.join(model_type_dir, "env_scaler.pkl")
                env_features_path = os.path.join(model_type_dir, "env_features.json")
                has_env_data = os.path.exists(env_scaler_path) and os.path.exists(env_features_path)
                
                # 对于GBLUP，还需要加载训练 data
                # For GBLUP, also need to load training data
                train_data_path = os.path.join(model_type_dir, "train_data.pkl") if model_type == 'gblup' else None
                
                required_files = [model_path, scaler_path, features_path]
                if model_type == 'gblup':
                    required_files.append(train_data_path)
                
                if not all(os.path.exists(p) for p in required_files if p is not None):
                    self._log(f"Warning: Trait {trait}'s {model_type} model files incomplete, skipping")
                    continue
                
                try:
                    # 对于transformerModel的特殊处理
                    # Special handling for transformer model
                    if model_type == 'transformer':
                        # 初始化Model变量
                        # Initialize model variable
                        model_loaded = False
                        
                        # 检查是否是TransformerRegressor实例
                        # Check if it's a TransformerRegressor instance
                        if TF_AVAILABLE:
                            # 尝试UsingTensorFlow版本
                            # Try using TensorFlow version
                            try:
                                from tensorflow.keras.models import load_model
                                model = TransformerRegressor()
                                model.load(model_path.replace('.pkl', ''))
                                model_loaded = True
                            except Exception as e:
                                self._log(f"TensorFlow version Transformer load failed: {str(e)}")
                        
                        if not model_loaded and CUSTOM_TRANSFORMER_AVAILABLE:
                            # 使用自定义实现
                            # Use custom implementation
                            try:
                                model = CustomTransformerRegressor()
                                # 尝试多种可能的参数文件路径格式
                                # Try multiple possible parameter file path formats
                                params = {}
                                model_dir = os.path.dirname(model_path)
                                
                                # 检查的参数文件路径列表
                                # List of parameter file paths to check
                                possible_params_paths = [
                                    model_path.replace('.pkl', '_params.json'),
                                    os.path.join(model_dir, 'best_model_params.json'),
                                    os.path.join(model_dir, 'params.json')
                                ]
                                
                                # 尝试找到存在的参数文件
                                # Try to find existing parameter file
                                found_params_path = None
                                for path in possible_params_paths:
                                    if os.path.exists(path):
                                        found_params_path = path
                                        break
                                
                                # 如果找到参数文件，则加载
                                # If parameter file is found, load it
                                if found_params_path:
                                    try:
                                        with open(found_params_path, 'r') as f:
                                            params = json.load(f)
                                        self._log(f"Successfully loaded params file: {found_params_path}")
                                        # 设置参数
                                        # Set parameters
                                        if isinstance(params, dict):
                                            model.set_params(**params)
                                    except Exception as e:
                                        self._log(f"Error loading transformer params: {str(e)}")
                                else:
                                    self._log(f"No params file found, trying to search model directory")
                                
                                # 尝试加载joblibModel
                                # Try loading joblib model
                                joblib_path = model_path.replace('.pkl', '.joblib')
                                if os.path.exists(joblib_path):
                                    try:
                                        model.model = joblib.load(joblib_path)
                                        model_loaded = True
                                    except Exception as e:
                                        self._log(f"Error loading transformer model file: {str(e)}")
                                
                                # 处理可能的属性缺失
                                # Handle possible missing attributes
                                if not hasattr(model, 'scaler'):
                                    from sklearn.preprocessing import StandardScaler
                                    model.scaler = StandardScaler()
                                
                                # 检查params字典中是否有scaler_mean和scaler_scale
                                # Check if params dict has scaler_mean and scaler_scale
                                if isinstance(params, dict):
                                    try:
                                        if 'scaler_mean' in params and 'scaler_scale' in params:
                                            model.scaler.mean_ = np.array(params['scaler_mean'])
                                            model.scaler.scale_ = np.array(params['scaler_scale'])
                                    except Exception as e:
                                        self._log(f"Error setting scaler params: {str(e)}")
                            except Exception as e:
                                self._log(f"Custom Transformer load failed: {str(e)}")
                        
                        # 如果Model加载失败，处理方式
                        # Handle model loading failure
                        if not model_loaded:
                            # 尝试直接加载pickle文件作为备选
                            # Try loading pickle file directly as fallback
                            try:
                                if os.path.exists(model_path):
                                    self._log(f"Transformer model load failed, trying direct load of raw model file: {model_path}")
                                    model = joblib.load(model_path)
                                    model_loaded = True
                            except Exception as e:
                                self._log(f"Direct model file load failed: {str(e)}")
                            
                            # 如果仍然加载失败，尝试Using其他现有Model作为备选
                            # If still fails, try using other existing models as fallback
                            if not model_loaded:
                                self._log(f"All Transformer model loading attempts failed, trying alternative models")
                                
                                # 检查是否有其他Model文件可用（如rr_blup, rf, xgboost等)
                                # Check if other model files are available (e.g., rr_blup, rf, xgboost, etc.)
                                alternative_models = ['rr_blup', 'rf', 'xgboost']
                                alternative_model_loaded = False
                                
                                for alt_model_type in alternative_models:
                                    alt_model_path = model_path.replace('transformer', alt_model_type)
                                    if os.path.exists(alt_model_path):
                                        try:
                                            self._log(f"Trying to load alternative model: {alt_model_type} from {alt_model_path}")
                                            model = joblib.load(alt_model_path)
                                            alternative_model_loaded = True
                                            self._log(f"Successfully loaded alternative model: {alt_model_type}")
                                            break
                                        except Exception as e:
                                            self._log(f"Loading alternative model {alt_model_type} failed: {str(e)}")
                                
                                # 如果找不到可用的备选Model，创建并预训练一个简单的Ridge回归Model
                                # If no fallback model available, create a simple Ridge regression model
                                if not alternative_model_loaded:
                                    self._log(f"No alternative model available, creating simple Ridge regression model with default params")
                                    from sklearn.linear_model import Ridge
                                    model = Ridge(alpha=1.0)
                                    # 标记Model为已加载（即使它尚未拟合，但我们会在Predict时处理)
                                    # Mark model as loaded (even if not fitted yet, handled during prediction)
                                    model_loaded = True
                                    # 保存这个Info，以便在Predict时知道这是一个回退Model
                                    # Save this info so we know it's a fallback model during prediction
                                    model._is_fallback = True
                    else:
                        # 其他Model正常加载
                        # Load other models normally
                        model = joblib.load(model_path)
                    
                    scaler = joblib.load(scaler_path)
                    with open(features_path, 'r') as f:
                        valid_features = json.load(f)
                    
                    # 加载环境因子相关 data
                    # Load environmental factor related data
                    env_scaler = None
                    env_features = None
                    if has_env_data:
                        env_scaler = joblib.load(env_scaler_path)
                        with open(env_features_path, 'r') as f:
                            env_features = json.load(f)
                    
                    # 初始化字典结构
                    # Initialize dictionary structure
                    if trait not in self.models:
                        self.models[trait] = {}
                        self.scalers[trait] = {}
                        self.valid_loci[trait] = {}
                        self.train_data[trait] = {}
                    
                    self.models[trait][model_type] = {
                        'model': model,
                        'has_env_data': has_env_data
                    }
                    self.scalers[trait][model_type] = scaler
                    self.valid_loci[trait][model_type] = valid_features
                    
                    # 记录Model标记Info
                    # Log model marker information
                    self._log(f"  Trait {trait} - Model {model_type} contains {len(valid_features)} marker loci")
                    
                    # 保存环境因子相关Info
                    # Save environmental factor related information
                    if has_env_data:
                        if 'env_scalers' not in self.__dict__:
                            self.env_scalers = {}
                            self.env_features = {}
                        self.env_scalers[(trait, model_type)] = env_scaler
                        self.env_features[(trait, model_type)] = env_features
                    
                    # 加载GBLUP的训练 data
                    # Load GBLUP training data
                    if model_type == 'gblup':
                        self.train_data[trait][model_type] = joblib.load(train_data_path)
                    
                    self._log(f"成功加载Trait {trait}'s {model_type} model{'(includes env factors)' if has_env_data else ''}")
                except Exception as e:
                    self._log(f"加载Trait {trait}'s {model_type} model失败: {str(e)}")
    
    def _calculate_complementarity(self, trait_predictions):
        """计算Model之间的互补性指标
        
        Parameters:
            trait_predictions: 各Model的预测结果DataFrame
            
        返回: / Returns:
            互补性矩阵
        """
        # 计算Model之间的相关系数矩阵
        # Calculate correlation coefficient matrix between models
        corr_matrix = trait_predictions.corr()
        # 互补性 = 1 - 相关性
        # Complementarity = 1 - correlation
        complementarity = 1 - corr_matrix
        # 对角线元素设为1（Model自身的互补性为1)
        # Set diagonal elements to 1 (self-complementarity is 1)
        np.fill_diagonal(complementarity.values, 1)
        return complementarity
    
    def _select_best_models(self, trait, trait_cols, trait_predictions, top_n=3):
        """智能选择最佳Model组合
        
        Parameters:
            trait: 性状名称
            trait_cols: model列名列表
            trait_predictions: 预测结果DataFrame
            top_n: 选择的Model数量
            
        返回: / Returns:
            选择的Model列名列表和对应的权重
        """
        model_scores = {}
        model_names = [col.split('_')[-1] for col in trait_cols]
        
        # 获取Model性能分数
        # Get model performance scores
        if hasattr(self, 'model_performance') and trait in self.model_performance:
            for i, col in enumerate(trait_cols):
                model_type = model_names[i]
                if model_type in self.model_performance[trait] and 'r2' in self.model_performance[trait][model_type]:
                    # 综合考虑R2和其他指标
                    # Comprehensively consider R2 and other metrics
                    r2 = self.model_performance[trait][model_type]['r2']
                    mae = self.model_performance[trait][model_type].get('mae', float('inf'))
                    mse = self.model_performance[trait][model_type].get('mse', float('inf'))
                    
                    # 计算综合分数
                    # Calculate composite score
                    # 优先考虑R2，同时考虑误差（误差越小越好)
                    # Prioritize R2 while considering errors (smaller errors are better)
                    score = r2 * (1 / (1 + np.log(max(1, mse))))
                    model_scores[col] = score
        
        # 如果没有性能 data，Using默认权重
        # If no performance data, use default weights
        if not model_scores:
            model_scores = {col: 1.0 for col in trait_cols}
        
        # 计算Model互补性
        # Calculate model complementarity
        complementarity = self._calculate_complementarity(trait_predictions)
        
        # 基于性能和互补性进行智能选择
        # Perform intelligent selection based on performance and complementarity
        selected_cols = []
        remaining_cols = list(trait_cols)
        
        # 先选择性能最好的Model
        # First select the best performing model
        if model_scores:
            best_model = max(model_scores, key=model_scores.get)
            selected_cols.append(best_model)
            remaining_cols.remove(best_model)
            
            # 继续选择互补性最好的Model
            # Then continue selecting models with best complementarity
            while len(selected_cols) < min(top_n, len(trait_cols)) and remaining_cols:
                best_complementarity = -1
                best_comp_model = None
                
                for col in remaining_cols:
                    # 计算该Model vs 已选Model的平均互补性
                    # Calculate average complementarity with already selected models
                    avg_comp = np.mean([complementarity.loc[col, sel_col] for sel_col in selected_cols])
                    # 结合性能得分
                    # Combine with performance score
                    combined_score = 0.6 * avg_comp + 0.4 * model_scores.get(col, 0)
                    
                    if combined_score > best_complementarity:
                        best_complementarity = combined_score
                        best_comp_model = col
                
                if best_comp_model:
                    selected_cols.append(best_comp_model)
                    remaining_cols.remove(best_comp_model)
        
        # 如果没有足够的Model被选中，添加剩余的Model
        # If not enough models selected, add remaining models
        if len(selected_cols) < min(top_n, len(trait_cols)):
            selected_cols.extend(remaining_cols[:min(top_n, len(trait_cols)) - len(selected_cols)])
        
        # 为选中的Model计算权重
        # Calculate weights for selected models
        weights = np.zeros(len(selected_cols))
        for i, col in enumerate(selected_cols):
            weights[i] = model_scores.get(col, 1.0)
        
        # 归一化权重
        # Normalize weights
        weights = weights / weights.sum() if weights.sum() > 0 else np.ones(len(selected_cols)) / len(selected_cols)
        
        self._log(f"  Trait {trait} 智能选择了 {len(selected_cols)} models: {', '.join(selected_cols)}")
        
        return selected_cols, weights
    
    def _calculate_adaptive_weights(self, trait, trait_cols, trait_predictions, base_weights=None):
        """计算自适应权重，考虑Model性能、互补性和Predict稳定性
        
        Parameters:
            trait: 性状名称
            trait_cols: model列名列表
            trait_predictions: 预测结果DataFrame
            base_weights: 基础权重
            
        返回: / Returns:
            自适应权重数组
        """
        # 获取基础权重（如果没有提供，UsingR2计算)
        # Get base weights (if not provided, calculate using R2)
        if base_weights is None:
            base_weights = np.ones(len(trait_cols)) / len(trait_cols)
            
            if hasattr(self, 'model_performance') and trait in self.model_performance:
                model_scores = []
                for col in trait_cols:
                    model_type = col.split('_')[-1]
                    if model_type in self.model_performance[trait] and 'r2' in self.model_performance[trait][model_type]:
                        model_scores.append(self.model_performance[trait][model_type]['r2'])
                    else:
                        model_scores.append(0.0)
                
                if sum(model_scores) > 0:
                    base_weights = np.array(model_scores) / sum(model_scores)
        
        # 计算互补性权重
        # Calculate complementarity weights
        complementarity = self._calculate_complementarity(trait_predictions)
        comp_weights = np.mean(complementarity, axis=1)
        comp_weights = comp_weights / comp_weights.sum() if comp_weights.sum() > 0 else np.ones_like(comp_weights) / len(comp_weights)
        
        # 计算Predict稳定性（标准差的倒数)
        # Calculate prediction stability (inverse of standard deviation)
        # 这里简化处理，Using跨样本的Predict一致性
        # Simplified: use cross-sample prediction consistency
        stability_scores = 1 / (1 + trait_predictions.std(axis=0))
        stability_weights = stability_scores / stability_scores.sum() if stability_scores.sum() > 0 else np.ones_like(stability_scores) / len(stability_scores)
        
        # 结合多种权重因素
        # Combine multiple weight factors
        # 权重分配比例：性能40%，互补性30%，稳定性30%
        # Weight allocation: 40% performance, 30% complementarity, 30% stability
        adaptive_weights = 0.4 * np.array(base_weights) + 0.3 * comp_weights + 0.3 * stability_weights
        adaptive_weights = adaptive_weights / adaptive_weights.sum() if adaptive_weights.sum() > 0 else np.ones_like(adaptive_weights) / len(adaptive_weights)
        
        return adaptive_weights
    
    def _calculate_stacking_weights(self, trait, trait_cols, trait_predictions, predictions_df):
        """UsingStacking策略计算权重
        
        Parameters:
            trait: 性状名称
            trait_cols: model列名列表
            trait_predictions: 预测结果DataFrame
            predictions_df: 完整的预测结果DataFrame
            
        返回: / Returns:
            Stacking权重数组
        """
        # 检查是否有Actual Value用于训练元Model
        # Check if there are actual values for training meta-model
        actual_col = f"{trait}_actual"
        if actual_col not in predictions_df.columns:
            # 如果没有Actual Value，回退到自适应权重
            # If no actual values, fall back to adaptive weights
            return self._calculate_adaptive_weights(trait, trait_cols, trait_predictions)
        
        y_actual = predictions_df[actual_col].dropna()
        if len(y_actual) < len(predictions_df) * 0.3:  # 如果缺失Value太多
            return self._calculate_adaptive_weights(trait, trait_cols, trait_predictions)
        
        # 获取有效的Predicted Value和Actual Value
        # Get valid prediction and actual values
        valid_idx = y_actual.index
        X_meta = trait_predictions.loc[valid_idx]
        y_meta = y_actual
        
        try:
            # Using简单线性回归作为元Model
            # Use simple linear regression as meta-model
            from sklearn.linear_model import RidgeCV
            
            # Using交叉验证的Ridge回归作为元Model
            # Use cross-validated Ridge regression as meta-model
            meta_model = RidgeCV(alphas=[0.1, 1.0, 10.0], cv=5)
            meta_model.fit(X_meta, y_meta)
            
            # 获取特征系数作为权重
            # Get feature coefficients as weights
            weights = meta_model.coef_
            
            # 处理负权重（可以选择保留或置零)
            # Handle negative weights (can keep or zero out)
            weights = np.maximum(weights, 0)  # 确保权重非负
            
            # 归一化
            # Normalize
            weights = weights / weights.sum() if weights.sum() > 0 else np.ones_like(weights) / len(weights)
            
            return weights
        except Exception as e:
            self._log(f"  Trait {trait} 的Stacking权重计算失败: {str(e)}")
            # 失败时回退到自适应权重
            # Fall back to adaptive weights on failure
            return self._calculate_adaptive_weights(trait, trait_cols, trait_predictions)
    

    
    def _optimize_best_model(self, trait, best_model_col, predictions_df, pred_cols):
        """基于互补性对最佳Model进行辅助优化，并比较不同集成方法
        
        Parameters:
            trait: 性状名称
            best_model_col: 性能最佳的Model列名
            predictions_df: 预测结果DataFrame
            pred_cols: 所有候选Predict列列表
            
        返回: / Returns:
            优化后的Predicted Value
        """
        actual_col = f"{trait}_actual"
        
        # 内存优化：直接引用而不是复制
        # Memory optimization: reference directly instead of copying
        best_pred = predictions_df[best_model_col]
        
        # 如果没有Actual Value，无法计算互补性，直接返回最佳Model的Predict
        # If no actual values, can't calculate complementarity, return best model predictions
        if actual_col not in predictions_df.columns:
            return best_pred
        
        y_actual = predictions_df[actual_col].dropna()
        if len(y_actual) <= 10:
            return best_pred
        
        # 内存优化：过滤掉不存在的列
        # Memory optimization: filter out non-existent columns
        valid_pred_cols = [col for col in pred_cols if col in predictions_df.columns]
        
        # 内存优化：直接获取候选列，减少中间列表
        # Memory optimization: get candidate columns directly, reduce intermediate lists
        candidate_cols = [col for col in valid_pred_cols if col != best_model_col and col != actual_col]
        
        # 内存优化：不再计算ensemble_mean和ensemble_median，因为主要Using单Model进行优化
        # Memory optimization: no longer compute ensemble_mean/median, mainly use single model
        # 只有在实际有集成Model时才考虑
        # Only consider when actual ensemble models exist
        ensemble_cols = [col for col in candidate_cols if '_ensemble_' in col]
        
        # 内存优化：限制候选列数量，只考虑主要Model
        # Memory optimization: limit candidate columns, only consider main models
        main_model_keywords = ['transformer', 'rf', 'rr_blup', 'xgboost']
        main_candidates = []
        for col in candidate_cols:
            if any(keyword in col for keyword in main_model_keywords):
                main_candidates.append(col)
        
        # 如果主要Model不足，再加入其他候选列
        # If main models are insufficient, add other candidate columns
        if len(main_candidates) < 3:
            main_candidates.extend([col for col in candidate_cols if col not in main_candidates])
            main_candidates = main_candidates[:5]  # 最多考虑5个候选Model
        
        # 计算互补性和贡献度 - 只针对主要候选Model
        # Calculate complementarity and contribution - only for main candidates
        complementarity_scores = {}
        
        for col in main_candidates:
            try:
                # 内存优化：减少索引交集计算的内存Using
                # Memory optimization: reduce memory usage of index intersection calculations
                best_notna = predictions_df[best_model_col].notna()
                col_notna = predictions_df[col].notna()
                y_notna = predictions_df[actual_col].notna()
                valid_mask = best_notna & col_notna & y_notna
                
                if valid_mask.sum() > 5:
                    # 内存优化：直接在有效位置上计算，避免创建新的索引
                    # Memory optimization: compute directly on valid positions, avoid creating new indices
                    best_values = predictions_df.loc[valid_mask, best_model_col].values
                    col_values = predictions_df.loc[valid_mask, col].values
                    y_values = predictions_df.loc[valid_mask, actual_col].values
                    
                    # 计算残差相关系数（衡量互补性)
                    # Calculate residual correlation coefficient (measuring complementarity)
                    best_residuals = y_values - best_values
                    
                    # 使用numpy计算相关性，更高效
                    # Use numpy for correlation calculation, more efficient
                    residual_corr = np.corrcoef(col_values, best_residuals)[0, 1]
                    direct_corr = np.corrcoef(col_values, y_values)[0, 1]
                    
                    # 综合互补性评分
                    # Composite complementarity score
                    complementarity_score = abs(residual_corr) * (1 + direct_corr)
                    complementarity_scores[col] = complementarity_score
            except Exception:
                continue
        
        # 选择互补性最好的Model进行辅助优化
        # Select model with best complementarity for auxiliary optimization
        if complementarity_scores:
            # 按互补性分数排序
            # Sort by complementarity score
            sorted_models = sorted(complementarity_scores.items(), key=lambda x: x[1], reverse=True)
            
            # 内存优化：简化日志输出
            # Memory optimization: simplify log output
            if len(sorted_models) > 0:
                top_model, top_score = sorted_models[0]
                self._log(f"  Trait {trait} 最佳互补Model: {top_model} (互补性评分: {top_score:.4f})")
            
            # 只选择互补性最好的前2个Model进行优化
            # Only select top 2 models with best complementarity for optimization
            top_complementary_models = sorted_models[:2]
            
            # 内存优化：直接创建numpy数组进行计算，避免pandas Series操作
            # Memory optimization: create numpy arrays directly, avoid pandas Series operations
            optimized_pred = best_pred.values.copy()
            best_pred_values = best_pred.values
            
            # Using加权平均策略，基于互补性分数分配权重
            # Use weighted average strategy, assign weights based on complementarity scores
            total_score = sum(s[1] for s in top_complementary_models)
            if total_score > 0:
                weights = {model: score / total_score for model, score in top_complementary_models}
            else:
                weights = {model: 0.5 for model, _ in top_complementary_models}
            
            # 确保最佳Model的权重至少为0.5
            # Ensure best model weight is at least 0.5
            best_model_weight = 0.5
            complementary_weight_total = 0.5
            
            for model_col, _ in top_complementary_models:
                try:
                    # 计算互补Model的权重
                    # Calculate complementarity model weight
                    model_weight = weights[model_col] * complementary_weight_total
                    
                    # 对有 data的部分进行加权融合
                    # Perform weighted fusion on parts with data
                    valid_mask = predictions_df[best_model_col].notna() & predictions_df[model_col].notna()
                    if valid_mask.sum() > 0:
                        # 获取ModelPredicted Value
                        # Get model prediction values
                        model_values = predictions_df.loc[valid_mask, model_col].values
                        
                        # 加权融合：直接在numpy数组上操作
                        # Weighted fusion: operate directly on numpy arrays
                        optimized_pred[valid_mask] = (
                            best_model_weight * best_pred_values[valid_mask] + 
                            model_weight * model_values
                        )
                        
                        self._log(f"  Trait {trait} Using互补Model {model_col} 进行优化，权重: {model_weight:.4f}")
                except Exception as e:
                    self._log(f"  Trait {trait} model优化失败: {str(e)}")
            
            # 验证优化效果
            # Validate optimization effect
            try:
                valid_idx = y_actual.index.intersection(optimized_pred.dropna().index)
                if len(valid_idx) > 5:
                    original_corr = best_pred.loc[valid_idx].corr(y_actual.loc[valid_idx])
                    optimized_corr = optimized_pred.loc[valid_idx].corr(y_actual.loc[valid_idx])
                    
                    if optimized_corr > original_corr:
                        improvement = optimized_corr - original_corr
                        self._log(f"  Trait {trait} Predict优化成功，相关性提升: {improvement:.4f} ({original_corr:.4f} → {optimized_corr:.4f})")
                        return optimized_pred
                    else:
                        self._log(f"  Trait {trait} 优化无提升，保留原始最佳ModelPredict")
            except Exception as e:
                self._log(f"  Trait {trait} 优化效果验证失败: {str(e)}")
        
        # 如果优化失败或没有提升，返回原始最佳ModelPredict
        # If optimization fails or shows no improvement, return original best model predictions
        return best_pred
    
    def _select_best_prediction_column(self, trait, predictions_df, pred_cols):
        """智能选择best prediction column，优先基于ModelR² Value选择最优Model
        
        Parameters:
            trait: 性状名称
            predictions_df: 预测结果DataFrame
            pred_cols: 候选Predict列列表
            
        返回: / Returns:
            best prediction column名
        """
        actual_col = f"{trait}_actual"
        best_model_col = None
        best_score = -1
        
        # 第一步：优先UsingModel性能 data（R²)选择最佳单Model - 这是主要的选择依据
        # Step 1: Prioritize model performance (R2) to select best single model - primary criterion
        if hasattr(self, 'model_performance') and trait in self.model_performance:
            # 先检查单Model性能
            # First check single model performance
            single_model_performances = {}
            for model_type in self.model_performance[trait]:
                if 'r2' in self.model_performance[trait][model_type]:
                    col_name = f"{trait}_{model_type}"
                    if col_name in pred_cols:
                        # 只考虑单Model（非集成Model)
                        # Only consider single models (not ensemble models)
                        if not any(ens in col_name for ens in ['ensemble', 'best_prediction']):
                            single_model_performances[col_name] = self.model_performance[trait][model_type]['r2']
            
            if single_model_performances:
                # 按R²排序并记录所有单Model性能
                # Sort by R2 and record all single model performances
                sorted_models = sorted(single_model_performances.items(), key=lambda x: x[1], reverse=True)
                self._log(f"  Trait {trait} single model performance ranking (based on R²):")
                for model, r2 in sorted_models:
                    self._log(f"    {model}: R²={r2:.4f}")
                
                # 找出R²最高的单Model
                # Find the single model with highest R2
                best_model_col = sorted_models[0][0]
                best_score = sorted_models[0][1]
                self._log(f"  Trait {trait} 的Best single model (based on R²): {best_model_col} (R²: {best_score:.4f})")
                
                # 计算该Model的实际性能（Pearson和Spearman Correlation)
                # Calculate actual performance of this model (Pearson and Spearman correlation)
                if actual_col in predictions_df.columns:
                    y_actual = predictions_df[actual_col].dropna()
                    valid_idx = y_actual.index.intersection(predictions_df[best_model_col].dropna().index)
                    if len(valid_idx) > 5:
                        pearson_corr = predictions_df.loc[valid_idx, best_model_col].corr(y_actual.loc[valid_idx])
                        spearman_corr = predictions_df.loc[valid_idx, best_model_col].corr(y_actual.loc[valid_idx], method='spearman')
                        self._log(f"  Best single model actual performance: Pearson={pearson_corr:.4f},,, Spearman={spearman_corr:.4f}")
        
        # 第二步：如果基于R²选择失败，UsingActual Value计算相关性（Pearson和Spearman)
        # Step 2: If R2-based selection fails, use actual values to calculate correlation
        if not best_model_col and actual_col in predictions_df.columns:
            y_actual = predictions_df[actual_col].dropna()
            if len(y_actual) > 5:
                # 创建一个包含所有Predict列性能的字典
                # Create a dictionary with all prediction column performances
                model_performances = {}
                
                for col in pred_cols:
                    try:
                        # 计算 vs Actual Value的Pearson和Spearman Correlation
                        # Calculate Pearson and Spearman correlation with actual values
                        valid_idx = y_actual.index.intersection(predictions_df[col].dropna().index)
                        if len(valid_idx) > 5:
                            pearson = predictions_df.loc[valid_idx, col].corr(y_actual.loc[valid_idx])
                            spearman = predictions_df.loc[valid_idx, col].corr(y_actual.loc[valid_idx], method='spearman')
                            total_score = pearson + spearman
                            model_performances[col] = (total_score, pearson, spearman)
                            
                            if total_score > best_score or (total_score == best_score and pearson > (model_performances[best_model_col][1] if best_model_col else 0)):
                                best_score = total_score
                                best_model_col = col
                    except Exception:
                        pass
                
                if model_performances:
                    # 按总分排序并记录所有Model的性能
                    # Sort by total score and record all model performances
                    sorted_models = sorted(model_performances.items(), key=lambda x: (x[1][0], x[1][1]), reverse=True)
                    self._log(f"  Trait {trait} model performance ranking (based on Pearson+Spearman total):")
                    for model, (total, pearson, spearman) in sorted_models:
                        self._log(f"    {model}: 总分={total:.6f}, Pearson={pearson:.6f},,, Spearman={spearman:.6f}")
                    
                    # 找出总分最高的Model
                    # Find the model with highest total score
                    best_model_col = sorted_models[0][0]
                    best_total, best_pearson, best_spearman = sorted_models[0][1]
                    self._log(f"  Trait {trait} 的Best model (based on correlation): {best_model_col} (总分: {best_total:.6f})")
        
        # 第三步：如果基于相关性选择失败，再UsingModel性能 data（更广泛的检查)
        # Step 3: If correlation-based selection fails, try model performance data again
        if not best_model_col and hasattr(self, 'model_performance') and trait in self.model_performance:
            for col in pred_cols:
                try:
                    # 单Model直接Using其性能分数
                    # Use performance score directly for single models
                    model_type = col.split('_')[-1]
                    if model_type in self.model_performance[trait] and 'r2' in self.model_performance[trait][model_type]:
                        r2 = self.model_performance[trait][model_type]['r2']
                        if r2 > best_score:
                            best_score = r2
                            best_model_col = col
                except Exception:
                    pass
        
        # 第四步：如果仍然没有找到最佳Model，Using默认策略
        # Step 4: If still no best model found, use default strategy
        if not best_model_col:
            # 优先检查集成Model
            # First check ensemble models
            ensemble_cols = [col for col in pred_cols if '_ensemble_' in col]
            if ensemble_cols:
                # 优先选择带ensemble的Model
                # Prefer models with ensemble in name
                for col in ensemble_cols:
                    if '_ensemble_mean' in col or '_ensemble_median' in col:
                        best_model_col = col
                        break
                
                if not best_model_col:
                    best_model_col = ensemble_cols[0]
                self._log(f"  Trait {trait}: Fallback selecting ensemble model: {best_model_col}")
            else:
                # 如果没有集成Model，选择第一个可用的Model
                # If no ensemble model, select first available model
                best_model_col = pred_cols[0] if pred_cols else None
                self._log(f"  Trait {trait}: Fallback selecting first available column: {best_model_col}")
                
        return best_model_col
        
        # 记录最终选择的最佳Model
        # Log the final selected best model
        if best_model_col:
            if best_score >= 0:
                self._log(f"  Selecting best performing model: {best_model_col} (分数: {best_score:.4f})")
            else:
                self._log(f"  Selecting best model: {best_model_col}")
            
            return best_model_col
        
        # 最终回退：如果没有找到最佳Model，优先选择ensemble_mean或ensemble_median
        # Final fallback: prefer ensemble_mean or ensemble_median
        for fallback in ['_ensemble_mean', '_ensemble_median']:
            for col in pred_cols:
                if fallback in col:
                    self._log(f"  Fallback selecting: {col}")
                    return col
        
        # 最后选择第一个可用的Model
        # Finally select the first available model
        return pred_cols[0] if pred_cols else None
    
    def ensemble_predict(self, predictions_df, ensemble_methods=None):
        """对多个Model的预测结果进行集成
        
        Parameters:
            predictions_df: 包含各Model预测结果的DataFrame
            ensemble_methods: 集成方法列表，可选'mean', 'median', 'weighted', 'smart', 'stacking'
        
        返回: / Returns:
            包含Ensemble Prediction结果的DataFrame
        """
        if ensemble_methods is None:
            # 内存优化：减少默认集成方法数量
            # Memory optimization: reduce number of default ensemble methods
            ensemble_methods = ['smart']
        
        self._log("\n" + "="*50)
        self._log("5. Multi-Model Ensemble Prediction")
        self._log("="*50)
        
        # 确保ensemble_methods是列表
        # Ensure ensemble_methods is a list
        if isinstance(ensemble_methods, str):
            ensemble_methods = [ensemble_methods]
        
        # 内存优化：不复制整个DataFrame，只创建必要的新列
        # Memory optimization: don't copy entire DataFrame, only create necessary new columns
        # 先创建一个只包含Sample ID和Actual Value的基础DataFrame
        # First create a base DataFrame with only sample IDs and actual values
        base_cols = ['sample_id'] + [f"{trait}_actual" for trait in self.traits if f"{trait}_actual" in predictions_df.columns]
        ensemble_df = predictions_df[base_cols].copy()
        
        # 内存优化：按需添加原始ModelPredict列
        # Memory optimization: add original model prediction columns as needed
        all_model_cols = []
        for trait in self.traits:
            model_cols = [col for col in predictions_df.columns if col.startswith(f"{trait}_") and col != f"{trait}_actual" and not any(keyword in col for keyword in ['ensemble', 'best_prediction', 'final'])]
            all_model_cols.extend(model_cols)
        
        # 去重并添加到结果DataFrame
        # Deduplicate and add to result DataFrame
        for col in list(set(all_model_cols)):
            if col in predictions_df.columns and col not in ensemble_df.columns:  # 增加检查，确保列存在
                ensemble_df[col] = predictions_df[col]
        
        # 对每个性状进行Ensemble Prediction
        # Perform ensemble prediction for each trait
        for trait in self.traits:
            # 找出该性状的所有ModelPredict列
            # Find all model prediction columns for this trait
            trait_cols = [col for col in ensemble_df.columns if col.startswith(f"{trait}_") and col != f"{trait}_actual" and not any(keyword in col for keyword in ['ensemble', 'best_prediction', 'final'])]
            
            if not trait_cols:
                self._log(f"未找到Trait {trait}, skipping ensemble")
                continue
            
            self._log(f"对Trait {trait} using {len(trait_cols)} models")
            
            # 内存优化：只在需要时获取Predicted Value的视图，不创建新副本
            # Memory optimization: get prediction views only when needed, don't create new copies
            try:
                trait_predictions = ensemble_df[trait_cols]
            except Exception as e:
                self._log(f"  获取Trait {trait} 的Predict data失败: {str(e)}")
                continue
            
            # 确保包含所有单Model列
            # Ensure all single model columns are included
            required_models = ['transformer', 'rf', 'rr_blup', 'xgboost']
            missing_models = []
            for model in required_models:
                if not any(col.endswith(model) for col in trait_cols):
                    missing_models.append(model)
            
            if missing_models:
                self._log(f"  Warning: Trait {trait} is missing predictions from the following models: {', '.join(missing_models)}")
            
            # 计算各Model的基础权重（基于Model性能)
            # Calculate base weights for each model (based on model performance)
            base_weights = None
            if hasattr(self, 'model_performance') and trait in self.model_performance:
                try:
                    # 尝试基于R2分数计算权重
                    # Try calculating weights based on R2 scores
                    model_r2 = {}
                    for model_type in self.model_performance[trait]:
                        if isinstance(self.model_performance[trait], dict) and 'r2' in self.model_performance[trait].get(model_type, {}):
                            col_name = f"{trait}_{model_type}"
                            if col_name in trait_cols:
                                model_r2[col_name] = self.model_performance[trait][model_type]['r2']
                    
                    if model_r2:
                        # 计算基础权重
                        # Calculate base weights
                        base_weights = np.array([model_r2.get(col, 0.0) for col in trait_cols])
                        # 内存优化：避免不必要的计算
                        # Memory optimization: avoid unnecessary calculations
                        weights_sum = base_weights.sum()
                        base_weights = base_weights / weights_sum if weights_sum > 0 else None
                except Exception as e:
                    self._log(f"  计算Trait {trait}: {str(e)}")
                    base_weights = None
            
            # 应用各种集成方法
            # Apply various ensemble methods
            for method in ensemble_methods:
                try:
                    if method == 'mean':
                        ensemble_pred = trait_predictions.mean(axis=1)
                    elif method == 'median':
                        ensemble_pred = trait_predictions.median(axis=1)
                    elif method == 'weighted' and base_weights is not None:
                        # 确保base_weights长度 vs trait_predictions列数匹配
                        # Ensure base_weights length matches trait_predictions column count
                        if len(base_weights) == len(trait_predictions.columns):
                            ensemble_pred = trait_predictions.dot(base_weights)
                        else:
                            self._log(f"  Weight length mismatch, falling back to mean ensemble")
                            ensemble_pred = trait_predictions.mean(axis=1)
                    elif method == 'smart':
                        try:
                            # 智能Model选择和权重分配
                            # Intelligent model selection and weight assignment
                            # 先检查_select_best_models方法是否存在
                            # First check if _select_best_models method exists
                            if hasattr(self, '_select_best_models'):
                                selected_cols, smart_weights = self._select_best_models(trait, trait_cols, trait_predictions)
                                # 确保选中的列在DataFrame中
                                # Ensure selected columns exist in DataFrame
                                valid_cols = [col for col in selected_cols if col in trait_predictions.columns]
                                if valid_cols:
                                    selected_weights = [smart_weights[i] for i, col in enumerate(selected_cols) if col in valid_cols]
                                    # 重新归一化权重
                                    # Re-normalize weights
                                    weights_sum = sum(selected_weights)
                                    selected_weights = np.array(selected_weights) / weights_sum if weights_sum > 0 else None
                                    if selected_weights is not None and len(selected_weights) == len(valid_cols):
                                        ensemble_pred = trait_predictions[valid_cols].dot(selected_weights)
                                    else:
                                        self._log(f"  Smart weight calculation failed, falling back to mean ensemble")
                                        ensemble_pred = trait_predictions.mean(axis=1)
                                else:
                                    self._log(f"  Trait {trait} smart selection failed, falling back to mean ensemble")
                                    ensemble_pred = trait_predictions.mean(axis=1)
                            else:
                                self._log(f"  Smart selection method not available, falling back to mean ensemble")
                                ensemble_pred = trait_predictions.mean(axis=1)
                        except Exception as e:
                            self._log(f"  Smart ensemble failed: {str(e)}, falling back to mean ensemble")
                            ensemble_pred = trait_predictions.mean(axis=1)
                    elif method == 'stacking':
                        try:
                            # 检查_calculate_stacking_weights方法是否存在
                            # Check if _calculate_stacking_weights method exists
                            if hasattr(self, '_calculate_stacking_weights'):
                                stacking_weights = self._calculate_stacking_weights(trait, trait_cols, trait_predictions, ensemble_df)
                                # 确保权重长度 vs 列数匹配
                                # Ensure weight length matches column count
                                if stacking_weights is not None and len(stacking_weights) == len(trait_predictions.columns):
                                    ensemble_pred = trait_predictions.dot(stacking_weights)
                                else:
                                    self._log(f"  Stacking权重计算失败, falling back to mean ensemble")
                                    ensemble_pred = trait_predictions.mean(axis=1)
                            else:
                                self._log(f"  Stacking方法不存在, falling back to mean ensemble")
                                ensemble_pred = trait_predictions.mean(axis=1)
                        except Exception as e:
                            self._log(f"  Stacking ensemble failed: {str(e)}, falling back to mean ensemble")
                            ensemble_pred = trait_predictions.mean(axis=1)
                    else:
                        self._log(f"  Unknown ensemble method: {method}, skipping")
                        continue
                    
                    # 保存集成结果
                    # Save ensemble result
                    result_col = f"{trait}_ensemble_{method}"
                    ensemble_df[result_col] = ensemble_pred
                    
                    # 记录Ensemble PredictionInfo
                    # Log ensemble prediction information
                    self._log(f"  Trait {trait}'s {method} ensemble prediction complete")
                except Exception as e:
                    self._log(f"  Trait {trait}'s {method} ensemble prediction failed: {str(e)}")
                    # 失败时创建一个默认的Predict列
                    # Create a default prediction column on failure
                    result_col = f"{trait}_ensemble_{method}"
                    ensemble_df[result_col] = 0.0  # Using默认Value0
                    continue
            
            # 内存优化：删除不再需要的中间变量
            # Memory optimization: delete intermediate variables no longer needed
            del trait_predictions
            
            # 不再比较ensemble_mean和ensemble_median的性能，它们仅作为优化过程中可能Using的辅助Info
            # No longer compare ensemble_mean/median performance; they are only auxiliary info
        
        # 为每个性状选择best prediction column并进行优化
        # Select best prediction column for each trait and optimize
        for trait in self.traits:
            # 找出该性状的所有Predict列（包括原始和集成)
            # Find all prediction columns for this trait (including original and ensemble)
            trait_pred_cols = [col for col in ensemble_df.columns if col.startswith(f"{trait}_") and col != f"{trait}_actual"]
            
            if not trait_pred_cols:
                continue
            
            # 选择best prediction column（优先选择性能最好的单Model)
            # Select best prediction column (prioritize best performing single model)
            best_pred_col = self._select_best_prediction_column(trait, ensemble_df, trait_pred_cols)
            
            # 内存优化：直接引用而不是复制
            # Memory optimization: reference directly instead of copying
            self._log(f"  Trait {trait} 的Best single model: {best_pred_col}")
            
            # 内存优化：先创建列，稍后再赋Value
            ensemble_df[f"{trait}_best_prediction"] = pd.Series(index=ensemble_df.index)
            ensemble_df[f"{trait}_best_prediction"] = ensemble_df[best_pred_col]
            
            # 然后尝试Using其他Model对最佳Predict进行优化
            self._log(f"  对Trait {trait} 的最佳Model {best_pred_col} 进行优化")
            optimized_pred = self._optimize_best_model(trait, best_pred_col, ensemble_df, trait_pred_cols)
            
            # 内存优化：只在有Actual Value列时进行性能计算
            need_performance_check = False
            actual_col = f"{trait}_actual"
            if actual_col in ensemble_df.columns:
                y_actual = ensemble_df[actual_col].dropna()
                if len(y_actual) > 5:
                    need_performance_check = True
            
            # 只有在需要性能检查时才计算性能对比
            if need_performance_check:
                y_actual = ensemble_df[actual_col].dropna()
                # 计算原始最佳Model性能
                orig_valid_idx = y_actual.index.intersection(ensemble_df[best_pred_col].dropna().index)
                if len(orig_valid_idx) > 5:
                    orig_pearson = ensemble_df.loc[orig_valid_idx, best_pred_col].corr(y_actual.loc[orig_valid_idx])
                    orig_spearman = ensemble_df.loc[orig_valid_idx, best_pred_col].corr(y_actual.loc[orig_valid_idx], method='spearman')
                    orig_total = orig_pearson + orig_spearman
                    
                    # 计算优化后Model性能
                    opt_valid_idx = y_actual.index.intersection(optimized_pred.dropna().index)
                    if len(opt_valid_idx) > 5:
                        opt_pearson = optimized_pred.loc[opt_valid_idx].corr(y_actual.loc[opt_valid_idx])
                        opt_spearman = optimized_pred.loc[opt_valid_idx].corr(y_actual.loc[opt_valid_idx], method='spearman')
                        opt_total = opt_pearson + opt_spearman
                        
                        # 如果优化有提升，更新best_prediction
                        if opt_total > orig_total:
                            self._log(f"  Optimization successful! Performance improvement: {opt_total - orig_total:.4f}")
                            ensemble_df[f"{trait}_best_prediction"] = optimized_pred
                        else:
                            self._log(f"  No improvement from optimization, keeping original best single model")
            else:
                # 如果没有Actual Value，直接Using优化结果
                ensemble_df[f"{trait}_best_prediction"] = optimized_pred
            
            # 内存优化：只在需要时计算性能指标
            if actual_col in ensemble_df.columns:
                y_actual = ensemble_df[actual_col].dropna()
                valid_idx = y_actual.index.intersection(optimized_pred.dropna().index)
                if len(valid_idx) > 5:
                    best_pearson = optimized_pred.loc[valid_idx].corr(y_actual.loc[valid_idx])
                    best_spearman = optimized_pred.loc[valid_idx].corr(y_actual.loc[valid_idx], method='spearman')
                    best_total = best_pearson + best_spearman
                    self._log(f"  Trait {trait} Optimized best prediction performance: Pearson={best_pearson:.6f},,, Spearman={best_spearman:.6f}, 总分={best_total:.6f}")
            
            # 内存优化：直接引用而不是复制
            # Memory optimization: reference directly instead of copying
            # 保存最终最佳预测结果
            # Save final best prediction result
            ensemble_df[f"{trait}_final_best_prediction"] = ensemble_df[f"{trait}_best_prediction"]
            
            # 内存优化：只在需要时计算最终性能指标
            if actual_col in ensemble_df.columns:
                y_actual = ensemble_df[actual_col].dropna()
                try:
                    final_valid_idx = y_actual.index.intersection(ensemble_df[f"{trait}_final_best_prediction"].dropna().index)
                    if len(final_valid_idx) > 5:
                        final_pearson = ensemble_df.loc[final_valid_idx, f"{trait}_final_best_prediction"].corr(y_actual.loc[final_valid_idx])
                        final_spearman = ensemble_df.loc[final_valid_idx, f"{trait}_final_best_prediction"].corr(y_actual.loc[final_valid_idx], method='spearman')
                        self._log(f"\n  Trait {trait} Final best prediction solution: based on {best_pred_col} optimization")
                        self._log(f"  Final best prediction performance: Pearson={final_pearson:.6f},,, Spearman={final_spearman:.6f}")
                        self._log(f"  Final best prediction total score: {final_pearson + final_spearman:.6f}")
                    else:
                        self._log(f"\n  Trait {trait} Final best prediction solution: based on {best_pred_col} optimization")
                        self._log(f"  Final best prediction performance:  data不足")
                except Exception as e:
                    self._log(f"\n  Trait {trait} Final best prediction solution: based on {best_pred_col} optimization")
                    self._log(f"  Failed to calculate final best prediction performance: {str(e)}")
                    
            self._log(f"  Final best prediction column name: {trait}_final_best_prediction")
            
            # 内存优化：清理不再需要的中间列
            # Memory optimization: clean up intermediate columns no longer needed
            for col in list(ensemble_df.columns):
                if (col.startswith(f"{trait}_") and 
                    col not in [f"{trait}_actual", f"{trait}_best_prediction", f"{trait}_final_best_prediction"] and
                    any(keyword in col for keyword in ['ensemble', 'transformer', 'rf', 'rr_blup', 'xgboost'])):
                    # 保留原始Model列直到所有性状处理完成
                    # Keep original model columns until all traits are processed
                    pass
        
        # 保留所有需要的列，包括原始ModelPredict列
        # Keep all required columns, including original model prediction columns
        keep_cols = ['sample_id']
        for trait in self.traits:
            # 保留Actual Value列（如果存在)
            # Keep actual value column (if exists)
            if f"{trait}_actual" in ensemble_df.columns:
                keep_cols.append(f"{trait}_actual")
            # 保留所有ModelPredict列
            # Keep all model prediction columns
            for model_type in ['transformer', 'rf', 'rr_blup', 'xgboost']:
                model_col = f"{trait}_{model_type}"
                if model_col in ensemble_df.columns:
                    keep_cols.append(model_col)
            # 仅当存在时才保留最佳Predict和最终Predict列
            # Only keep best prediction and final prediction columns if they exist
            best_pred_col = f"{trait}_best_prediction"
            if best_pred_col in ensemble_df.columns:
                keep_cols.append(best_pred_col)
            final_pred_col = f"{trait}_final_best_prediction"
            if final_pred_col in ensemble_df.columns:
                keep_cols.append(final_pred_col)
        
        # 去重并仅保留这些列
        # Deduplicate and keep only these columns
        keep_cols = list(set(keep_cols))
        # 确保至少保留sample_id列
        # Ensure at least sample_id column is kept
        if keep_cols:
            ensemble_df = ensemble_df[keep_cols]
        
        # 强制垃圾回收
        # Force garbage collection
        import gc
        gc.collect()
        
        return ensemble_df
    
    def _generate_comparison_plots(self, predictions_df, sample_ids=None, max_samples=20):
        """Generating 单ModelPredict、多ModelPredict和Actual Value的对比图表
        
        Parameters:
            predictions_df: 包含预测结果的DataFrame
            sample_ids: 要显示的Sample ID列表，None表示随机选择
            max_samples: 最大显示Sample Count
        """
        self._log("\n" + "="*50)
        self._log("6. Generate Prediction Comparison Plots")
        self._log("="*50)
        
        # 确保sample_ids是列表
        # Ensure sample_ids is a list
        if sample_ids is None:
            # 随机选择一些样本进行可视化
            # Randomly select some samples for visualization
            sample_count = min(max_samples, len(predictions_df))
            sample_ids = predictions_df['sample_id'].sample(sample_count).tolist()
        else:
            # 限制Sample Count
            # Limit sample count
            if len(sample_ids) > max_samples:
                self._log(f"Sample count exceeds {max_samples}, only showing first {max_samples} samples per batch")
                sample_ids = sample_ids[:max_samples]
        
        # 过滤要显示的样本
        # Filter samples to display
        display_df = predictions_df[predictions_df['sample_id'].isin(sample_ids)]
        
        # 对每个性状Generating 对比图表
        # Generate comparison plots for each trait
        for trait in self.traits:
            # 获取该性状的所有Predict列（包括单Model和集成Model)
            # Get all prediction columns for this trait (including single and ensemble models)
            trait_cols = [col for col in display_df.columns if 
                         (col.startswith(f"{trait}_") and 
                          not col.endswith('_actual'))]
            
            if not trait_cols:
                continue
            
            # 添加Actual Value列（如果存在)
            # Add actual value column (if exists)
            actual_col = f"{trait}_actual"
            has_actual = actual_col in display_df.columns
            
            # 准备绘图 data
            # Prepare plot data
            plot_data = []
            for idx, row in display_df.iterrows():
                for col in trait_cols:
                    plot_data.append({
                        'sample_id': row['sample_id'],
                        'value': row[col],
                        'type': 'ensemble' if 'ensemble' in col else 'single_model',
                        'model': col.split('_')[-1] if 'ensemble' in col else col.split('_')[1],
                        'trait': trait
                    })
                
                # 添加Actual Value（如果有)
                # Add actual value (if available)
                if has_actual and pd.notna(row[actual_col]):
                    plot_data.append({
                        'sample_id': row['sample_id'],
                        'value': row[actual_col],
                        'type': 'actual',
                        'model': 'actual',
                        'trait': trait
                    })
            
            plot_df = pd.DataFrame(plot_data)
            
            # 创建对比图表
            # Create comparison plot
            plt.figure(figsize=(14, 8))
            
            # 设置颜色
            # Set colors
            color_map = {
                'single_model': '#2E86AB',
                'ensemble': '#27AE60',
                'actual': '#E74C3C'
            }
            
            # 绘制对比图
            # Draw comparison plot
            sns.boxplot(x='sample_id', y='value', hue='type', data=plot_df, palette=color_map)
            plt.title(f'样本Trait {trait} Prediction Comparison')
            plt.xlabel('Sample ID')
            plt.ylabel(f'{trait} Value')
            plt.xticks(rotation=45, ha='right')
            plt.legend(title='Prediction Type')
            plt.tight_layout()
            
            # 保存图表
            # Save plot
            plot_path = os.path.join(self.plots_dir, f'{trait}_prediction_comparison.png')
            plt.savefig(plot_path, dpi=300)
            plt.close()
            
            self._log(f"  Trait {trait} prediction comparison plot saved to: {plot_path}")
            
            # Generating 散点对比图（如果有Actual Value)
            # Generate scatter comparison plot (if actual values exist)
            if has_actual:
                # 对每个集成方法Generating  vs Actual Value的散点图
                # Generate scatter plots against actual values for each ensemble method
                ensemble_cols = [col for col in trait_cols if 'ensemble' in col]
                for ensemble_col in ensemble_cols:
                    plt.figure(figsize=(10, 8))
                    
                    # Actual Value vs 集成Predicted Value
                    # Actual vs ensemble prediction
                    sns.scatterplot(x=actual_col, y=ensemble_col, data=display_df)
                    
                    # 添加回归线
                    # Add regression line
                    sns.regplot(x=actual_col, y=ensemble_col, data=display_df, scatter=False, color='red')
                    
                    # 添加对角线
                    # Add diagonal line
                    min_val = min(display_df[actual_col].min(), display_df[ensemble_col].min())
                    max_val = max(display_df[actual_col].max(), display_df[ensemble_col].max())
                    plt.plot([min_val, max_val], [min_val, max_val], 'k--')
                    
                    plt.title(f'Trait {trait} Actual Value vs {ensemble_col.split("_")[-1]} 集成Predicted Value')
                    plt.xlabel(f'{trait} Actual Value')
                    plt.ylabel(f'{trait} {ensemble_col.split("_")[-1]} 集成Predicted Value')
                    plt.tight_layout()
                    
                    # 保存图表
                    # Save plot
                    scatter_path = os.path.join(self.plots_dir, f'{trait}_{ensemble_col.split("_")[-1]}_actual_vs_predicted_scatter.png')
                    plt.savefig(scatter_path, dpi=300)
                    plt.close()
                    
                    self._log(f"  Trait {trait}'s {ensemble_col.split('_')[-1]} Ensemble Prediction vs Actual Value对比图已保存至: {scatter_path}")
    
    def predict_phenotypes(self, geno_file, env_file=None, ensemble_methods=['mean', 'median'], compare_with_actual=False, actual_file=None, chunk_size=10000):
        """Predict新样本的表型，支持环境因子 data和多Model联合Predict（优化版，支持大 data量)
        
        Parameters:
            geno_file: 基因型 data文件路径
            env_file: 环境因子 data文件路径（可选)
            ensemble_methods: 集成方法列表，可选'mean', 'median', 'weighted'，默认['mean', 'median']
            compare_with_actual: 是否 vs Actual Value进行对比（需要在 data中有Actual Value)
            actual_file: Actual Value文件路径（Excel格式)，用于correlation analysis和Predicted Value范围调整
            chunk_size: 批处理的Sample Count量，默认为10000
            
        返回: / Returns:
            包含预测结果和集成结果的DataFrame
        """
        if not self.models:
            if self.user_model_dir:
                self.load_models(self.user_model_dir)
            else:
                error_msg = "No models found, please train models first or specify model directory"
                self._log(f"Error: {error_msg}")
                raise ValueError(error_msg)
        
        self._log("\n" + "="*50)
        self._log("4. Predict新Sample Trait（内存优化版)")
        self._log("="*50)
        
        # 如果Predict时提供了环境因子文件，则加载
        # Load environmental factor file if provided
        new_env_data = None
        new_env_features = None
        
        if env_file and os.path.exists(env_file):
            self._log(f"加载新样本环境因子 data: {env_file}")
            try:
                env_data = pd.read_excel(
                    env_file,
                    na_values=['NA', 'na', 'Na', ''],
                    keep_default_na=True,
                    dtype={self.env_id_col: str}
                )
                env_data.columns = env_data.columns.str.strip()
                env_data = env_data.rename(columns={self.env_id_col: 'sample_id'})

                # 提取环境因子列（排除 sample_id 和非数值列，与训练阶段逻辑一致）
                if len(env_data.columns) < 60:
                    self._log(f"Warning: Env factor data has fewer than 60 columns, will use all available columns (excluding sample ID)")
                    env_features = [col for col in env_data.columns if col != 'sample_id' and col != '编号' and env_data[col].dtype in ['int64', 'float64']]
                else:
                    env_features = [col for col in env_data.columns[1:60] if col != 'sample_id' and col != '编号' and env_data[col].dtype in ['int64', 'float64']]

                new_env_features = env_features
                new_env_data = env_data[['sample_id'] + new_env_features]
                
                self._log(f"新样本环境因子 data形状: {new_env_data.shape}")
            except Exception as e:
                self._log(f"新样本Env factor data loading failed: {str(e)}, will ignore env factors")
                new_env_data = None
        
        # 首先获取基因型 data的列Info和Sample Count量
        # First get column info and sample count of genotype data
        self._log(f"获取基因型 dataInfo: {geno_file}")
        try:
            # 只读取表头和前几行来获取列Info
            # Only read header and first few rows to get column info
            geno_sample = pd.read_csv(
                geno_file,
                sep='\t',
                header=0,
                nrows=5,
                dtype=str,
                keep_default_na=False,
                na_filter=False
            )
            geno_sample.columns = geno_sample.columns.str.strip()
            
            # 检查并标准化Sample ID列名
            # Check and standardize sample ID column name
            if self.geno_id_col not in geno_sample.columns:
                error_msg = f"Genotype data not found'{self.geno_id_col}'列，请检查列名"
                self._log(f"Error: {error_msg}")
                raise ValueError(error_msg)
            
            # 估算总Sample Count（避免一性读取全部 data)
            # Estimate total sample count (avoid reading all data at once)
            with open(geno_file, 'r') as f:
                total_rows = sum(1 for _ in f) - 1  # 减去表头行
            
            self._log(f"Estimated total samples: {total_rows}, will use batch processing, {chunk_size} samples per batch")
            
            # 计算基因型文件首行标记 vs Model标记的匹配度
            # Calculate matching rate between genotype file markers and model markers
            self._log("\n" + "="*50)
            self._log("5. Calculate Genotype Marker Matching Rate")
            self._log("="*50)
            self._log(f"Starting comparison of input genotype file markers and model markers...")
            
            # 获取输入基因型文件的所有标记（排除Sample ID列)
            # Get all markers from input genotype file (excluding sample ID column)
            input_markers = set(geno_sample.columns) - {self.geno_id_col}
            self._log(f"Number of markers in input genotype file: {len(input_markers)}")
            
            # 计算每个性状和Model的marker matching rate
            # Calculate marker matching rate for each trait and model
            marker_matching_results = []
            
            for trait in self.traits:
                for model_type in self.models_to_use:
                    if trait in self.valid_loci and model_type in self.valid_loci[trait]:
                        model_markers = set(self.valid_loci[trait][model_type])
                        
                        # 计算匹配的标记数量
                        # Calculate number of matched markers
                        matched_markers = input_markers.intersection(model_markers)
                        match_count = len(matched_markers)
                        
                        # 计算匹配度（匹配标记数 / model标记总数)
                        # Calculate matching rate (matched markers / total model markers)
                        match_rate = match_count / len(model_markers) if model_markers else 0
                        
                        self._log(f"Trait {trait} - Model {model_type}: 匹配度 = {match_rate:.4f} ({match_count}/{len(model_markers)})")
                        
                        # 保存匹配结果
                        # Save matching result
                        marker_matching_results.append({
                            'trait': trait,
                            'model': model_type,
                            'input_markers_count': len(input_markers),
                            'model_markers_count': len(model_markers),
                            'matched_markers_count': match_count,
                            'matching_rate': match_rate
                        })
            
            # 保存marker matching rate结果到CSV文件
            # Save marker matching results to CSV file
            if marker_matching_results:
                matching_df = pd.DataFrame(marker_matching_results)
                # 确保输出目录存在
                # Ensure output directory exists
                os.makedirs(self.output_root, exist_ok=True)
                matching_file_path = os.path.join(self.output_root, "genotype_marker_matching_results.csv")
                matching_df.to_csv(matching_file_path, index=False)
                self._log(f"Marker matching rate results saved to: {matching_file_path}")
                # 输出匹配度摘要统计
                # Output matching rate summary statistics
                avg_match_rate = matching_df['matching_rate'].mean()
                min_match_rate = matching_df['matching_rate'].min()
                max_match_rate = matching_df['matching_rate'].max()
                self._log(f"Marker matching rate stats: mean={avg_match_rate:.4f},, min={min_match_rate:.4f},, max={max_match_rate:.4f}")
        except Exception as e:
            self._log(f"获取基因型 dataInfo失败: {str(e)}")
            raise
        
        # 初始化预测结果存储
        # Initialize prediction result storage
        all_results = []
        prediction_columns = None
        
        # 批处理 data
        # Batch process data
        total_chunks = (total_rows + chunk_size - 1) // chunk_size
        self._log(f"将 data分为{total_chunks} batches for processing")
        
        for chunk_idx in range(total_chunks):
            start_row = chunk_idx * chunk_size
            self._log(f"\n处理批 {chunk_idx+1}/{total_chunks}, starting from row {start_row}")
            
            # 读取批 data
            # Read batch data
            try:
                geno_chunk = pd.read_csv(
                    geno_file,
                    sep='\t',
                    header=0,
                    skiprows=lambda x: x > 0 and x < start_row + 1,
                    nrows=chunk_size,
                    dtype=str,
                    keep_default_na=False,
                    na_filter=False
                )
                geno_chunk.columns = geno_chunk.columns.str.strip()
                geno_chunk = geno_chunk.rename(columns={self.geno_id_col: 'sample_id'})
                
                self._log(f"批 data形状: {geno_chunk.shape}")
                
                # 清洗基因型 data
                # Clean genotype data
                cleaned_geno = self.clean_genotype_data(geno_chunk)
                
                # 合并环境因子 data（如果有)
                # Merge environmental factor data (if available)
                if new_env_data is not None:
                    # 只合并当前批需要的环境 data，减少内存Using
                    # Only merge env data needed for current batch, reduce memory usage
                    current_env_data = new_env_data[new_env_data['sample_id'].isin(cleaned_geno['sample_id'])]
                    combined_data = pd.merge(
                        cleaned_geno,
                        current_env_data,
                        on='sample_id',
                        how='left'
                    )
                else:
                    combined_data = cleaned_geno
                
                # 存储当前批的预测结果
                # Store current batch prediction results
                chunk_predictions = {'sample_id': combined_data['sample_id']}
                
                # 对每个表型和Model进行预测
                # Predict for each trait and model
                for trait in self.traits:
                    for model_type in self.models_to_use:
                        if trait not in self.models or model_type not in self.models[trait] or \
                           trait not in self.valid_loci or model_type not in self.valid_loci[trait]:
                            continue  # 批量处理时减少日志输出
                        
                        model_info = self.models[trait][model_type]
                        use_env_data = model_info['has_env_data']
                        
                        # 每10个批才输出一详细Info
                        # Output detailed info every 10 batches
                        if chunk_idx % 10 == 0:
                            self._log(f"  Using {model_type} modelPredictTrait {trait}...")
                        
                        model = model_info['model']
                        scaler = self.scalers[trait][model_type]
                        valid_features = self.valid_loci[trait][model_type]
                        
                        # 检查是否需要环境因子但未提供
                        # Check if env factors are needed but not provided
                        if use_env_data and (new_env_data is None or (trait, model_type) not in self.env_features):
                            continue
                        
                        # 检查是否有足够的特征
                        # Check if there are enough features
                        missing_features = [f for f in valid_features if f not in combined_data.columns]
                        available_features = [f for f in valid_features if f in combined_data.columns]
                        
                        # 检查是否有足够的特征
                        # Check if there are enough features
                        if len(available_features) < 5:
                            continue
                        
                        # 编码基因型部分特征
                        # Encode genotype features
                        # 创建包含所有有效特征的DataFrame，缺失的特征用0填充
                        # Create DataFrame with all valid features, fill missing ones with 0
                        X_new = pd.DataFrame(index=combined_data.index)
                        
                        # 先添加可用的特征
                        # First add available features
                        X_new[available_features] = combined_data[available_features]
                        
                        # 添加缺失的特征并填充0
                        # Add missing features and fill with 0
                        if missing_features:
                            X_new[missing_features] = 0
                        
                        # 处理基因型特征（字符串转数值)
                        # Process genotype features (string to numeric)
                        geno_feature_cols = [f for f in valid_features if f not in new_env_features] if new_env_features else valid_features
                        for col in geno_feature_cols:
                            X_new[col] = X_new[col].map(self.genotype_encoding)
                        
                        # 处理缺失Value
                        # Handle missing values
                        X_new = X_new.map(lambda x: np.nan if x is None else x)
                        X_new = X_new.fillna(X_new.mean())
                        if X_new.isna().sum().sum() > 0:
                            X_new = X_new.fillna(0)
                        
                        # 标准化特征
                        # Standardize features
                        try:
                            X_new_scaled = scaler.transform(X_new)
                        except:
                            X_new_scaled = X_new.values
                        
                        # Predict
                        try:
                            if model_type == 'gblup':
                                # GBLUP需要训练 data进行预测
                                # GBLUP requires training data for prediction
                                if trait not in self.train_data or model_type not in self.train_data[trait]:
                                    continue
                                predictions = model.predict(X_new_scaled)
                            else:
                                predictions = model.predict(X_new_scaled)
                        except Exception as e:
                            self._log(f"  model {model_type} PredictTrait {trait} 时出错: {str(e)}")
                            predictions = np.zeros(X_new_scaled.shape[0])
                        
                        # 保存预测结果
                        # Save prediction results
                        result_col = f"{trait}_{model_type}"
                        chunk_predictions[result_col] = predictions
                    
                # 创建批预测结果DataFrame
                # Create batch prediction results DataFrame
                chunk_df = pd.DataFrame(chunk_predictions)
                
                # 只有在第一批时才Generating 图表和详细Info
                # Only generate plots and detailed info for the first batch
                if chunk_idx == 0:
                    # 为第一批 dataGenerating PredictDistribution图表（减少图表Generating )
                    # Generate prediction distribution plots for first batch (reduce plot generation)
                    for trait in self.traits:
                        for model_type in self.models_to_use:
                            result_col = f"{trait}_{model_type}"
                            if result_col in chunk_df.columns:
                                try:
                                    plt.figure(figsize=(10, 6))
                                    sns.histplot(chunk_df[result_col], kde=True, color='#2E86AB')
                                    plt.title(f'样本批 {trait} ({model_type}) Predicted ValueDistribution')
                                    plt.xlabel('Predicted Value')
                                    plt.ylabel('Frequency')
                                    pred_dist_path = os.path.join(self.plots_dir, f'batch_{trait}_{model_type}_prediction_distribution.png')
                                    plt.savefig(pred_dist_path, dpi=300)
                                    plt.close()
                                except Exception as e:
                                    self._log(f"  Generating 图表失败: {str(e)}")
                    
                    # 记录第一批的列Info
                    # Record first batch column info
                    prediction_columns = list(chunk_df.columns)
                
                # 添加批预测结果到总结果
                # Add batch prediction results to total results
                all_results.append(chunk_df)
                
                # 清理内存
                # Clean memory
                variables_to_delete = ['geno_chunk', 'cleaned_geno', 'combined_data', 'chunk_predictions', 'chunk_df']
                # 只删除已经定义的变量
                # Only delete variables that have been defined
                for var in variables_to_delete:
                    if var in locals():
                        del locals()[var]
                # 单独处理X_new，因为它可能在某些情况下没有定义
                # Handle X_new separately as it may not be defined in some cases
                if 'X_new' in locals():
                    del X_new
                import gc
                gc.collect()
                
            except Exception as e:
                self._log(f"处理批 {chunk_idx+1} 时出错: {str(e)}")
                # 即使批失败，也创建一个包含ErrorInfo的DataFrame并添加到结果中
                # Even if batch fails, create a DataFrame with error info and add to results
                # 这样可以确保all_results不为空
                # This ensures all_results is not empty
                error_df = pd.DataFrame({
                    'sample_id': [],
                    'batch_error': [f"Batch {chunk_idx+1} failed: {str(e)}"]*0,
                    'error_timestamp': [datetime.now().isoformat()]*0
                })
                all_results.append(error_df)
                continue
        
        # 合并所有批的结果
        # Merge all batch results
        self._log("\n合并所有批的预测结果...")
        # 确保all_results不为空
        # Ensure all_results is not empty
        if not all_results:
            self._log("Warning: 所有批处理失败，创建空结果DataFrame")
            predictions_df = pd.DataFrame({'sample_id': []})
        else:
            predictions_df = pd.concat(all_results, ignore_index=True)
        
        # 加载Actual Value data并对Predicted Value进行范围调整
        # Load actual value data and adjust prediction value range
        if compare_with_actual and actual_file and os.path.exists(actual_file):
            try:
                self._log("\n加载Actual Value data并调整Predicted Value范围...")
                actual_data = pd.read_excel(actual_file)
                actual_data.columns = actual_data.columns.str.strip()
                actual_data = actual_data.rename(columns={self.pheno_id_col: 'sample_id'})
                
                for trait in self.traits:
                    if trait in actual_data.columns:
                        # 获取Actual Value的统计Info
                        # Get actual value statistics
                        actual_values = actual_data[trait].dropna()
                        actual_min = actual_values.min()
                        actual_max = actual_values.max()
                        actual_mean = actual_values.mean()
                        actual_std = actual_values.std()
                        
                        self._log(f"\nTrait {trait} Actual Value统计:")
                        self._log(f"  Min: {actual_min:.6f}")
                        self._log(f"  Max: {actual_max:.6f}")
                        self._log(f"  Mean: {actual_mean:.6f}")
                        self._log(f"  Std: {actual_std:.6f}")
                        
                        _trait_actual_stats = {'all_mean': float(actual_mean), 'all_std': float(actual_std)}
                        _trait_model_stats_actual = {}
                        
                        # 对每个Model的Predicted Value进行范围调整
                        # Adjust prediction value range for each model
                        for model_type in ['transformer', 'rf', 'rr_blup', 'xgboost']:
                            pred_col = f"{trait}_{model_type}"
                            if pred_col in predictions_df.columns:
                                # 获取ModelPredicted Value
                                # Get model prediction values
                                pred_values = predictions_df[pred_col]
                                
                                # 计算Predicted Value的统计Info
                                pred_min = pred_values.min()
                                pred_max = pred_values.max()
                                pred_mean = pred_values.mean()
                                pred_std = pred_values.std()
                                
                                self._log(f"\nModel {model_type} Predicted Value统计:")
                                self._log(f"  Before adjustmentMin: {pred_min:.6f}")
                                self._log(f"  Before adjustmentMax: {pred_max:.6f}")
                                self._log(f"  Before adjustmentMean: {pred_mean:.6f}")
                                self._log(f"  Before adjustmentStd: {pred_std:.6f}")
                                
                                _trait_model_stats_actual[model_type] = {
                                    'pred_mean': float(pred_mean),
                                    'pred_std': float(pred_std),
                                }
                                
                                # 对Predicted Value进行范围调整，使其 vs Actual Value范围匹配
                                # Adjust prediction value range to match actual value range
                                if pred_max > pred_min:  # 避免除以零
                                    # 方法1: 线性缩放，将Predicted Value范围映射到Actual Value范围
                                    # Method 1: Linear scaling, map prediction range to actual value range
                                    scaled_values = (pred_values - pred_min) / (pred_max - pred_min) * (actual_max - actual_min) + actual_min
                                    
                                    # 更新Predicted Value
                                    # Update prediction values
                                    predictions_df[pred_col] = scaled_values
                                    
                                    # 记录After adjustment的统计Info
                                    # Record adjusted statistics
                                    scaled_min = scaled_values.min()
                                    scaled_max = scaled_values.max()
                                    scaled_mean = scaled_values.mean()
                                    scaled_std = scaled_values.std()
                                    
                                    self._log(f"  After adjustmentMin: {scaled_min:.6f}")
                                    self._log(f"  After adjustmentMax: {scaled_max:.6f}")
                                    self._log(f"  After adjustmentMean: {scaled_mean:.6f}")
                                    self._log(f"  After adjustmentStd: {scaled_std:.6f}")
                                else:
                                    self._log(f"  Warning: model {model_type} 的Predicted Value范围为零，无法进行范围调整")
                        
                        if _trait_actual_stats and _trait_model_stats_actual:
                            rf_stats = _trait_model_stats_actual.get('rf')
                            if rf_stats:
                                adj_params = {
                                    'rf_mean': rf_stats['pred_mean'],
                                    'rf_std': rf_stats['pred_std'],
                                    'all_mean': _trait_actual_stats['all_mean'],
                                    'all_std': _trait_actual_stats['all_std'],
                                }
                                adj_file = os.path.join(self.output_root, f'adjustment_params_{trait}.json')
                                with open(adj_file, 'w') as f:
                                    json.dump(adj_params, f, indent=2)
                                self._log(f"\nSaving adjustment parameters: {adj_file}")
                                self._log(f"  rf_mean={adj_params['rf_mean']:.6f}, rf_std={adj_params['rf_std']:.6f}")
                                self._log(f"  all_mean={adj_params['all_mean']:.6f}, all_std={adj_params['all_std']:.6f}")
            except Exception as e:
                self._log(f"\n调整Predicted Value范围时出错: {str(e)}")
        else:
            # 没有提供Actual Value文件，Using所有Model的Predicted Value统计Info进行范围调整
            # No actual value file, use all model prediction statistics for range adjustment
            self._log("\n没有提供Actual Value文件，Using所有Model的Predicted Value统计Info进行范围调整...")
            
            for trait in self.traits:
                # 收集所有Model的Predicted Value
                # Collect prediction values from all models
                model_cols = []
                all_pred_values = []
                model_pred_dict = {}
                
                for model_type in ['transformer', 'rf', 'rr_blup', 'xgboost']:
                    pred_col = f"{trait}_{model_type}"
                    if pred_col in predictions_df.columns:
                        model_cols.append(pred_col)
                        pred_values = predictions_df[pred_col].values
                        model_pred_dict[pred_col] = pred_values
                        all_pred_values.extend(pred_values)
                
                if not model_cols:
                    continue
                
                # 计算所有Predicted Value的统计Info
                # Calculate statistics of all prediction values
                all_pred_values = np.array(all_pred_values)
                all_min = all_pred_values.min()
                all_max = all_pred_values.max()
                all_mean = all_pred_values.mean()
                all_std = all_pred_values.std()
                
                self._log(f"\nTrait {trait} 所有ModelPredicted Value统计:")
                self._log(f"  Min: {all_min:.6f}")
                self._log(f"  Max: {all_max:.6f}")
                self._log(f"  Mean: {all_mean:.6f}")
                self._log(f"  Std: {all_std:.6f}")
                
                _trait_all_stats = {'all_mean': float(all_mean), 'all_std': float(all_std)}
                _trait_model_stats = {}
                
                # 识别异常Model（Predicted Value范围 vs 其他Model差异过大)
                # Identify anomalous models (prediction range significantly different from others)
                model_ranges = {}  # 存储每个Model的Predict范围
                for pred_col, pred_values in model_pred_dict.items():
                    pred_min = pred_values.min()
                    pred_max = pred_values.max()
                    model_ranges[pred_col] = (pred_min, pred_max)
                
                # 计算Model间的范围差异
                # Calculate range differences between models
                range_differences = []
                for i, (col1, range1) in enumerate(model_ranges.items()):
                    for col2, range2 in list(model_ranges.items())[i+1:]:
                        # 计算两个Model范围的重叠程度
                        # Calculate overlap degree between two model ranges
                        overlap = max(0, min(range1[1], range2[1]) - max(range1[0], range2[0]))
                        total_range = max(range1[1], range2[1]) - min(range1[0], range2[0])
                        if total_range > 0:
                            overlap_ratio = overlap / total_range
                            range_differences.append((overlap_ratio, col1, col2))
                
                # 找出重叠程度最低的Model对
                # Find the model pair with lowest overlap
                range_differences.sort()
                
                # 如果存在重叠程度极低的Model对，说明可能存在异常Model
                # If there are model pairs with extremely low overlap, there may be anomalous models
                if range_differences and range_differences[0][0] < 0.1:
                    self._log(f"\nDetected anomalous model: {range_differences[0][1]} and {range_differences[0][2]} have almost no overlap in prediction range")
                
                # 对每个Model的Predicted Value进行范围调整
                # Adjust prediction value range for each model
                for pred_col in model_cols:
                    # 获取ModelPredicted Value
                    # Get model prediction values
                    pred_values = predictions_df[pred_col]
                    
                    # 计算Predicted Value的统计Info
                    pred_min = pred_values.min()
                    pred_max = pred_values.max()
                    pred_mean = pred_values.mean()
                    pred_std = pred_values.std()
                    
                    self._log(f"\nModel {pred_col.split('_')[-1]} Predicted Value统计:")
                    self._log(f"  Before adjustmentMin: {pred_min:.6f}")
                    self._log(f"  Before adjustmentMax: {pred_max:.6f}")
                    self._log(f"  Before adjustmentMean: {pred_mean:.6f}")
                    self._log(f"  Before adjustmentStd: {pred_std:.6f}")
                    
                    _model_name = pred_col.split('_')[-1]
                    _trait_model_stats[_model_name] = {
                        'pred_mean': float(pred_mean),
                        'pred_std': float(pred_std),
                    }
                    
                    # 对Predicted Value进行范围调整
                    if pred_max > pred_min:
                        # 方法：将每个Model的Predicted Value标准化，然后重新缩放到所有Model的均Value和标准差
                        # Method: standardize each model predictions, then rescale to all models mean and std
                        # 这样可以保持Model间的相对关系，同时使它们处于相同的数量级
                        # This preserves relative relationships between models while keeping them at same magnitude
                        if pred_std > 0:
                            # 标准化
                            # Standardize
                            z_scores = (pred_values - pred_mean) / pred_std
                            # 重新缩放到所有Model的均Value和标准差
                            # Rescale to all models mean and std
                            scaled_values = z_scores * all_std + all_mean
                        else:
                            # 如果ModelPredicted Value没有变化，将其设置为所有Model的均Value
                            # If model predictions have no variation, set them to the overall mean
                            scaled_values = np.full_like(pred_values, all_mean)
                        
                        # 更新Predicted Value
                        # Update prediction values
                        predictions_df[pred_col] = scaled_values
                        
                        # 记录After adjustment的统计Info
                        # Record adjusted statistics
                        scaled_min = scaled_values.min()
                        scaled_max = scaled_values.max()
                        scaled_mean = scaled_values.mean()
                        scaled_std = scaled_values.std()
                        
                        self._log(f"  After adjustmentMin: {scaled_min:.6f}")
                        self._log(f"  After adjustmentMax: {scaled_max:.6f}")
                        self._log(f"  After adjustmentMean: {scaled_mean:.6f}")
                        self._log(f"  After adjustmentStd: {scaled_std:.6f}")
                    else:
                        self._log(f"  Warning: model {pred_col.split('_')[-1]} 的Predicted Value范围为零，无法进行范围调整")
                
                if _trait_all_stats and _trait_model_stats:
                    rf_stats = _trait_model_stats.get('rf')
                    if rf_stats:
                        adj_params = {
                            'rf_mean': rf_stats['pred_mean'],
                            'rf_std': rf_stats['pred_std'],
                            'all_mean': _trait_all_stats['all_mean'],
                            'all_std': _trait_all_stats['all_std'],
                        }
                        adj_file = os.path.join(self.output_root, f'adjustment_params_{trait}.json')
                        with open(adj_file, 'w') as f:
                            json.dump(adj_params, f, indent=2)
                        self._log(f"\nSaving adjustment parameters: {adj_file}")
                        self._log(f"  rf_mean={adj_params['rf_mean']:.6f}, rf_std={adj_params['rf_std']:.6f}")
                        self._log(f"  all_mean={adj_params['all_mean']:.6f}, all_std={adj_params['all_std']:.6f}")
        
        # 添加多ModelEnsemble Prediction（仅在需要时执行一)
        # Add multi-model ensemble prediction (only once if needed)
        if ensemble_methods and not predictions_df.empty:
            predictions_df = self.ensemble_predict(predictions_df, ensemble_methods)
            
            # 为每个性状选择最佳预测结果
            # Select best prediction result for each trait
            for trait in self.traits:
                # 收集所有 vs 该性状相关的Predict列
                # Collect all prediction columns related to this trait
                pred_cols = [col for col in predictions_df.columns if col.startswith(f"{trait}_") and col != f"{trait}_actual"]
                
                if pred_cols:
                    self._log(f"\nSelecting best prediction model for trait {trait}")
                    
                    # 确保包含所有可能的Predict列
                    # Ensure all possible prediction columns are included
                    all_pred_cols = pred_cols.copy()
                    for model_type in ['transformer', 'rf', 'rr_blup', 'xgboost']:
                        model_col = f"{trait}_{model_type}"
                        if model_col in predictions_df.columns and model_col not in all_pred_cols:
                            all_pred_cols.append(model_col)
                    
                    # 调用选择方法
                    # Call selection method
                    best_col = self._select_best_prediction_column(trait, predictions_df, all_pred_cols)
                    
                    if best_col and best_col in predictions_df.columns:
                        # 添加best prediction column
                        # Add best prediction column
                        predictions_df[f"{trait}_best_prediction"] = predictions_df[best_col]
                        # 提取最佳ModelType
                        # Extract best model type
                        best_model_type = best_col.split('_')[-1]
                        self._log(f"Trait {trait} best prediction column: {best_col}")
                        self._log(f"Trait {trait} best model type: {best_model_type}")
                        
                        # 添加最佳ModelInfo列，记录Using的ModelType
                        # Add best model info column, recording the model type used
                        predictions_df[f"{trait}_best_model"] = best_model_type
                        
                        # 如果有Model性能 data，输出更多Info
                        # If model performance data exists, output more info
                        if hasattr(self, 'model_performance') and trait in self.model_performance:
                            if best_model_type in self.model_performance[trait]:
                                perf_data = self.model_performance[trait][best_model_type]
                                perf_info = []
                                if 'r2' in perf_data:
                                    perf_info.append(f"R²={perf_data['r2']:.4f}")
                                if 'mae' in perf_data:
                                    perf_info.append(f"MAE={perf_data['mae']:.4f}")
                                if 'rmse' in perf_data:
                                    perf_info.append(f"RMSE={perf_data['rmse']:.4f}")
                                if perf_info:
                                    self._log(f"Trait {trait} best model performance: {', '.join(perf_info)}")
                    else:
                        self._log(f"Warning: 无法为Trait {trait}")
        
        # 创建最佳ModelInfo汇总
        # Create best model info summary
        best_models_info = {}
        for trait in self.traits:
            best_model_col = f"{trait}_best_model"
            if best_model_col in predictions_df.columns:
                # 获取Using的最佳ModelType
                # Get the best model type used
                best_model_type = predictions_df[best_model_col].iloc[0] if not predictions_df.empty else "未知"
                best_models_info[trait] = best_model_type
                
                # 记录最佳ModelInfo到日志
                # Log best model information
                self._log(f"\nTrait {trait} best model used for prediction: {best_model_type}")
        
        # 保存最佳ModelInfo到单独的JSON文件
        # Save best model info to a separate JSON file
        best_models_path = os.path.join(self.output_root, "best_models_info.json")
        try:
            with open(best_models_path, 'w', encoding='utf-8') as f:
                json.dump(best_models_info, f, ensure_ascii=False, indent=2)
            self._log(f"Best model info saved to: {best_models_path}")
        except Exception as e:
            self._log(f"Failed to save best model info: {str(e)}")
        
        # 保存所有预测结果 - 为每个性状Generating 单独的合并文件
        # Save all prediction results - generate separate merged file for each trait
        # 确保sample_id列在第一列
        # Ensure sample_id column is first
        cols = predictions_df.columns.tolist()
        if 'sample_id' in cols:
            cols.remove('sample_id')
            cols.insert(0, 'sample_id')
            predictions_df = predictions_df[cols]
        
        # 为每个性状保存合并预测结果文件 {trait}.csv
        # Save merged prediction result file for each trait as {trait}.csv
        for trait_name in self.traits:
            trait_cols = ['sample_id']
            for col in predictions_df.columns:
                if col == 'sample_id':
                    continue
                if col.startswith(f"{trait_name}_"):
                    trait_cols.append(col)
            if len(trait_cols) > 1:
                trait_df = predictions_df[trait_cols].copy()
                predictions_path = os.path.join(self.output_root, f"{trait_name}.csv")
                self._log(f"\nSaving prediction results to: {predictions_path}")
                trait_df.to_csv(predictions_path, index=False, chunksize=50000)
        
        # 保存最佳Model汇总到CSV文件
        # Save best model summary to CSV file
        best_models_summary = []
        for trait in self.traits:
            best_model_col = f"{trait}_best_model"
            if best_model_col in predictions_df.columns:
                best_model_type = predictions_df[best_model_col].iloc[0] if not predictions_df.empty else "未知"
                best_models_summary.append({
                    'trait': trait,
                    'best_model': best_model_type
                })
        
        if best_models_summary:
            best_models_df = pd.DataFrame(best_models_summary)
            best_models_csv_path = os.path.join(self.output_root, "best_models_summary.csv")
            best_models_df.to_csv(best_models_csv_path, index=False)
            self._log(f"Best model summary saved to: {best_models_csv_path}")
        
        # 为每个Model单独保存预测结果
        # Save individual prediction results for each model
        self._log("\nSaving individual prediction results for each model...")
        for trait in self.traits:
            for model_type in self.models_to_use:
                # 检查该Model是否有预测结果
                # Check if this model has prediction results
                model_col = f"{trait}_{model_type}"
                if model_col in predictions_df.columns:
                    # 创建只包含Sample ID和当前Model预测结果的DataFrame
                    # Create DataFrame with only sample ID and current model prediction
                    model_predictions_df = predictions_df[['sample_id', model_col]].copy()
                    # 重命名预测结果列，使其更简洁
                    # Rename prediction result column to be more concise
                    model_predictions_df = model_predictions_df.rename(columns={model_col: 'prediction'})
                    # 保存到单独的文件
                    # Save to separate file
                    model_output_path = os.path.join(self.output_root, f"{trait}_{model_type}_predictions.csv")
                    model_predictions_df.to_csv(model_output_path, index=False, chunksize=50000)
                    self._log(f"  model {model_type} prediction results saved to: {model_output_path}")
        
        # 总是 vs new_samples_traits.xlsx进行correlation analysis
        # Always perform correlation analysis with new_samples_traits.xlsx
        self._perform_correlation_analysis(predictions_df, trait_name)
        
        self._log(f"\nAll trait predictions complete, processed {len(predictions_df)}  samples per batch")
        
        return predictions_df


class Application(tk.Tk):
    """图形用户界面应用程序，新增环境因子文件选择"""
    """Graphical User Interface application, with added environmental factor file selection"""
    def __init__(self):
        super().__init__()
        self.title("Phenotype Prediction System")
        self.geometry("900x750")
        self.configure(bg="#f0f0f0")
        
        # 设置中文字体
        # Set Chinese font
        self.font = ('SimHei', 10)
        
        # 创建标签页控件
        # Create tab control
        self.tab_control = ttk.Notebook(self)
        
        # 创建各个标签页
        # Create individual tabs
        self.train_tab = ttk.Frame(self.tab_control)
        self.predict_tab = ttk.Frame(self.tab_control)
        self.log_tab = ttk.Frame(self.tab_control)
        
        # 添加标签页
        # Add tabs
        self.tab_control.add(self.train_tab, text="Model Training")
        self.tab_control.add(self.predict_tab, text="Phenotype Prediction")
        self.tab_control.add(self.log_tab, text="Run Log")
        
        # 显示标签页
        # Display tabs
        self.tab_control.pack(expand=1, fill="both")
        
        # 初始化各个标签页的内容
        # Initialize content of each tab
        self.init_train_tab()
        self.init_predict_tab()
        self.init_log_tab()
        
        # 日志文本缓冲区
        # Log text buffer
        self.log_buffer = []
        
        # model系统实例
        # Model system instance
        self.system = None
        
        # Ensemble Prediction相关变量
        # Ensemble prediction related variables
        self.use_ensemble_var = tk.BooleanVar(value=False)
        self.ensemble_method_var = tk.StringVar(value="mean")
    
    def init_train_tab(self):
        """初始化训练标签页，新增环境因子文件选择"""
        """Initialize training tab, with added environmental factor file selection"""
        # 创建一个主框架
        # Create a main frame
        main_frame = ttk.Frame(self.train_tab, padding="10")
        main_frame.pack(fill="both", expand=True)
        
        # Trait data文件选择
        # Phenotype data file selection
        ttk.Label(main_frame, text="Trait data文件:", font=self.font).grid(row=0, column=0, sticky="w", pady=5)
        self.pheno_file_var = tk.StringVar()
        ttk.Entry(main_frame, textvariable=self.pheno_file_var, width=60).grid(row=0, column=1, pady=5)
        ttk.Button(main_frame, text="Browse...", command=self.browse_pheno_file).grid(row=0, column=2, padx=5)
        
        # 基因型 data文件选择
        # Genotype data file selection
        ttk.Label(main_frame, text="基因型 data文件:", font=self.font).grid(row=1, column=0, sticky="w", pady=5)
        self.geno_file_var = tk.StringVar()
        ttk.Entry(main_frame, textvariable=self.geno_file_var, width=60).grid(row=1, column=1, pady=5)
        ttk.Button(main_frame, text="Browse...", command=self.browse_geno_file).grid(row=1, column=2, padx=5)
        
        # 环境因子 data文件选择（新增)
        # Environmental factor data file selection (new)
        ttk.Label(main_frame, text="环境因子 data文件:", font=self.font).grid(row=2, column=0, sticky="w", pady=5)
        self.env_file_var = tk.StringVar()
        ttk.Entry(main_frame, textvariable=self.env_file_var, width=60).grid(row=2, column=1, pady=5)
        ttk.Button(main_frame, text="Browse...", command=self.browse_env_file).grid(row=2, column=2, padx=5)
        ttk.Label(main_frame, text="(Optional, leave empty to skip env factors)", font=('SimHei', 8)).grid(row=2, column=3, sticky="w")
        
        # Sample ID列名设置
        # Sample ID column name settings
        ttk.Label(main_frame, text="表型Sample ID列名:", font=self.font).grid(row=3, column=0, sticky="w", pady=5)
        self.pheno_id_var = tk.StringVar(value="sample_id")
        ttk.Entry(main_frame, textvariable=self.pheno_id_var, width=30).grid(row=3, column=1, sticky="w", pady=5)
        
        ttk.Label(main_frame, text="基因型Sample ID列名:", font=self.font).grid(row=4, column=0, sticky="w", pady=5)
        self.geno_id_var = tk.StringVar(value="sample_id")
        ttk.Entry(main_frame, textvariable=self.geno_id_var, width=30).grid(row=4, column=1, sticky="w", pady=5)
        
        ttk.Label(main_frame, text="环境因子Sample ID列名:", font=self.font).grid(row=5, column=0, sticky="w", pady=5)
        self.env_id_var = tk.StringVar(value="sample_id")
        ttk.Entry(main_frame, textvariable=self.env_id_var, width=30).grid(row=5, column=1, sticky="w", pady=5)
        
        # 选择分析的性状
        # Select traits to analyze
        ttk.Label(main_frame, text="Select Traits to Analyze:", font=self.font).grid(row=6, column=0, sticky="nw", pady=5)
        self.traits_frame = ttk.LabelFrame(main_frame, text="Available Traits")
        self.traits_frame.grid(row=6, column=1, sticky="nsew", pady=5)
        
        # 支持的性状列表
        # Supported trait list
        self.supported_traits = ['Vegetative_Stages', 'TKW', 'Increase_Ckratio', 'PH', 
                               'Effect_spike', 'GrainRate', 'Grain_number']
        self.trait_vars = {}
        for i, trait in enumerate(self.supported_traits):
            var = tk.BooleanVar(value=True)
            self.trait_vars[trait] = var
            ttk.Checkbutton(self.traits_frame, text=trait, variable=var).grid(row=i, column=0, sticky="w")
        
        # 选择Using的Model
        # Select models to use
        ttk.Label(main_frame, text="选择Using的Model:", font=self.font).grid(row=7, column=0, sticky="nw", pady=5)
        self.models_frame = ttk.LabelFrame(main_frame, text="可选Model")
        self.models_frame.grid(row=7, column=1, sticky="nsew", pady=5)
        
        # 支持的Model列表
        # Supported model list
        self.supported_models = ['rf', 'rr_blup', 'gblup', 'xgboost', 'lightgbm']
        self.model_vars = {}
        for i, model in enumerate(self.supported_models):
            var = tk.BooleanVar(value=True)
            self.model_vars[model] = var
            ttk.Checkbutton(self.models_frame, text=model, variable=var).grid(row=i, column=0, sticky="w")
        
        # 样本清洗参数（Using全局参数作为默认Value)
        param_frame = ttk.LabelFrame(main_frame, text="Sample Cleaning Parameters")
        param_frame.grid(row=8, column=0, columnspan=3, sticky="nsew", pady=10, padx=5)
        
        ttk.Label(param_frame, text="最大迭代数:", font=self.font).grid(row=0, column=0, sticky="w", pady=5, padx=10)
        self.max_iter_var = tk.IntVar(value=MAX_ITERATIONS)
        ttk.Spinbox(param_frame, from_=0, to=10, textvariable=self.max_iter_var, width=5).grid(row=0, column=1, pady=5)
        
        ttk.Label(param_frame, text="每迭代剔除比例:", font=self.font).grid(row=0, column=2, sticky="w", pady=5, padx=10)
        self.outlier_ratio_var = tk.DoubleVar(value=OUTLIER_RATIO)
        ttk.Spinbox(param_frame, from_=0.01, to=0.5, increment=0.01, textvariable=self.outlier_ratio_var, width=5).grid(row=0, column=3, pady=5)
        
        ttk.Label(param_frame, text="Max Total Outlier Ratio:", font=self.font).grid(row=0, column=4, sticky="w", pady=5, padx=10)
        self.max_total_outlier_ratio_var = tk.DoubleVar(value=MAX_TOTAL_OUTLIER)
        ttk.Spinbox(param_frame, from_=0.01, to=0.5, increment=0.01, textvariable=self.max_total_outlier_ratio_var, width=5).grid(row=0, column=5, pady=5)
        
        # Cross-validation parameters（Using全局参数作为默认Value)
        cv_frame = ttk.LabelFrame(main_frame, text="Cross-Validation Parameters")
        cv_frame.grid(row=9, column=0, columnspan=3, sticky="nsew", pady=10, padx=5)
        
        ttk.Label(cv_frame, text="小样本集交叉验证-fold数:", font=self.font).grid(row=0, column=0, sticky="w", pady=5, padx=10)
        self.cv_folds_small_var = tk.IntVar(value=CV_FOLDS_SMALL)
        ttk.Spinbox(cv_frame, from_=2, to=20, textvariable=self.cv_folds_small_var, width=5).grid(row=0, column=1, pady=5)
        
        ttk.Label(cv_frame, text="大样本集交叉验证-fold数:", font=self.font).grid(row=0, column=2, sticky="w", pady=5, padx=10)
        self.cv_folds_large_var = tk.IntVar(value=CV_FOLDS_LARGE)
        ttk.Spinbox(cv_frame, from_=2, to=20, textvariable=self.cv_folds_large_var, width=5).grid(row=0, column=3, pady=5)
        
        ttk.Label(cv_frame, text="最终交叉验证-fold数:", font=self.font).grid(row=1, column=0, sticky="w", pady=5, padx=10)
        self.final_cv_folds_var = tk.IntVar(value=FINAL_CV_FOLDS)
        ttk.Spinbox(cv_frame, from_=2, to=20, textvariable=self.final_cv_folds_var, width=5).grid(row=1, column=1, pady=5)
        
        ttk.Label(cv_frame, text="交叉验证重复次数:", font=self.font).grid(row=1, column=2, sticky="w", pady=5, padx=10)
        self.repeat_cv_times_var = tk.IntVar(value=REPEAT_CV_TIMES)
        ttk.Spinbox(cv_frame, from_=1, to=50, textvariable=self.repeat_cv_times_var, width=5).grid(row=1, column=3, pady=5)
        
        # 输出目录设置
        # Output directory settings
        ttk.Label(main_frame, text="Output Directory:", font=self.font).grid(row=10, column=0, sticky="w", pady=5)
        self.output_dir_var = tk.StringVar(value="phenotype_genotype_analysis_results")
        ttk.Entry(main_frame, textvariable=self.output_dir_var, width=60).grid(row=10, column=1, pady=5)
        ttk.Button(main_frame, text="Browse...", command=self.browse_output_dir).grid(row=10, column=2, padx=5)
        
        # 训练按钮
        # Start training button
        ttk.Button(main_frame, text="训练", command=self.start_training).grid(row=11, column=0, columnspan=3, pady=20)
        
        # 配置网格权重，使控件可以拉伸
        # Configure grid weights to allow widget stretching
        main_frame.columnconfigure(1, weight=1)
        self.traits_frame.columnconfigure(0, weight=1)
        self.models_frame.columnconfigure(0, weight=1)
        param_frame.columnconfigure(6, weight=1)
        cv_frame.columnconfigure(4, weight=1)
        for i in range(12):
            main_frame.rowconfigure(i, weight=1)
    
    def init_predict_tab(self):
        """初始化Predict标签页，新增环境因子文件选择"""
        """Initialize prediction tab, with added environmental factor file selection"""
        # 创建一个主框架
        # Create a main frame
        main_frame = ttk.Frame(self.predict_tab, padding="10")
        main_frame.pack(fill="both", expand=True)
        
        # model目录选择
        # Model directory selection
        ttk.Label(main_frame, text="Model目录:", font=self.font).grid(row=0, column=0, sticky="w", pady=5)
        self.model_dir_var = tk.StringVar()
        ttk.Entry(main_frame, textvariable=self.model_dir_var, width=60).grid(row=0, column=1, pady=5)
        ttk.Button(main_frame, text="Browse...", command=self.browse_model_dir).grid(row=0, column=2, padx=5)
        
        # 新样本基因型 data文件选择
        # New sample genotype data file selection
        ttk.Label(main_frame, text="新样本基因型 data:", font=self.font).grid(row=1, column=0, sticky="w", pady=5)
        self.new_geno_file_var = tk.StringVar()
        ttk.Entry(main_frame, textvariable=self.new_geno_file_var, width=60).grid(row=1, column=1, pady=5)
        ttk.Button(main_frame, text="Browse...", command=self.browse_new_geno_file).grid(row=1, column=2, padx=5)
        
        # 新样本环境因子 data文件选择（新增)
        # New sample environmental factor data file selection (new)
        ttk.Label(main_frame, text="新样本环境因子 data:", font=self.font).grid(row=2, column=0, sticky="w", pady=5)
        self.new_env_file_var = tk.StringVar()
        ttk.Entry(main_frame, textvariable=self.new_env_file_var, width=60).grid(row=2, column=1, pady=5)
        ttk.Button(main_frame, text="Browse...", command=self.browse_new_env_file).grid(row=2, column=2, padx=5)
        ttk.Label(main_frame, text="(Optional, should match training)", font=('SimHei', 8)).grid(row=2, column=3, sticky="w")
        
        # Sample ID列名设置
        # Sample ID column name settings
        ttk.Label(main_frame, text="基因型Sample ID列名:", font=self.font).grid(row=3, column=0, sticky="w", pady=5)
        self.predict_geno_id_var = tk.StringVar(value="sample_id")
        ttk.Entry(main_frame, textvariable=self.predict_geno_id_var, width=30).grid(row=3, column=1, sticky="w", pady=5)
        
        ttk.Label(main_frame, text="环境因子Sample ID列名:", font=self.font).grid(row=4, column=0, sticky="w", pady=5)
        self.predict_env_id_var = tk.StringVar(value="sample_id")
        ttk.Entry(main_frame, textvariable=self.predict_env_id_var, width=30).grid(row=4, column=1, sticky="w", pady=5)
        
        # 选择分析的性状（ vs 训练保持一致)
        ttk.Label(main_frame, text="Select Traits to Predict:", font=self.font).grid(row=5, column=0, sticky="nw", pady=5)
        self.predict_traits_frame = ttk.LabelFrame(main_frame, text="Available Traits")
        self.predict_traits_frame.grid(row=5, column=1, sticky="nsew", pady=5)
        
        self.predict_trait_vars = {}
        for i, trait in enumerate(self.supported_traits):
            var = tk.BooleanVar(value=True)
            self.predict_trait_vars[trait] = var
            ttk.Checkbutton(self.predict_traits_frame, text=trait, variable=var).grid(row=i, column=0, sticky="w")
        
        # 选择Using的Model（ vs 训练保持一致)
        ttk.Label(main_frame, text="选择Using的Model:", font=self.font).grid(row=6, column=0, sticky="nw", pady=5)
        self.predict_models_frame = ttk.LabelFrame(main_frame, text="可选Model")
        self.predict_models_frame.grid(row=6, column=1, sticky="nsew", pady=5)
        
        self.predict_model_vars = {}
        for i, model in enumerate(self.supported_models):
            var = tk.BooleanVar(value=True)
            self.predict_model_vars[model] = var
            ttk.Checkbutton(self.predict_models_frame, text=model, variable=var).grid(row=i, column=0, sticky="w")
        
        # 输出目录设置
        # Output directory settings
        ttk.Label(main_frame, text="预测结果输出目录:", font=self.font).grid(row=7, column=0, sticky="w", pady=5)
        self.predict_output_dir_var = tk.StringVar(value="phenotype_genotype_analysis_results")
        ttk.Entry(main_frame, textvariable=self.predict_output_dir_var, width=60).grid(row=7, column=1, pady=5)
        ttk.Button(main_frame, text="Browse...", command=self.browse_predict_output_dir).grid(row=7, column=2, padx=5)
        
        # Ensemble Prediction选项
        # Ensemble prediction options
        ttk.Label(main_frame, text="Ensemble Prediction设置:", font=self.font).grid(row=8, column=0, sticky="w", pady=5)
        self.use_ensemble_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(main_frame, text="Using多ModelEnsemble Prediction", variable=self.use_ensemble_var).grid(row=8, column=1, sticky="w", pady=5)
        
        # 集成方法选择
        # Ensemble method selection
        ttk.Label(main_frame, text="Ensemble Method:", font=self.font).grid(row=9, column=0, sticky="w", pady=5)
        self.ensemble_method_var = tk.StringVar(value="mean")
        ensemble_frame = ttk.Frame(main_frame)
        ensemble_frame.grid(row=9, column=1, sticky="w", pady=5)
        
        ttk.Radiobutton(ensemble_frame, text="均Value (Mean)", variable=self.ensemble_method_var, value="mean").pack(side="left", padx=5)
        ttk.Radiobutton(ensemble_frame, text="Median", variable=self.ensemble_method_var, value="median").pack(side="left", padx=5)
        ttk.Radiobutton(ensemble_frame, text="Weighted", variable=self.ensemble_method_var, value="weighted").pack(side="left", padx=5)
        
        # Predict按钮
        # Start prediction button
        ttk.Button(main_frame, text="Predict", command=self.start_prediction).grid(row=10, column=0, columnspan=3, pady=20)
        
        # 配置网格权重，使控件可以拉伸
        # Configure grid weights to allow widget stretching
        main_frame.columnconfigure(1, weight=1)
        self.predict_traits_frame.columnconfigure(0, weight=1)
        self.predict_models_frame.columnconfigure(0, weight=1)
        for i in range(11):
            main_frame.rowconfigure(i, weight=1)
    
    def init_log_tab(self):
        """初始化日志标签页"""
        """Initialize log tab"""
        # 创建一个主框架
        # Create a main frame
        main_frame = ttk.Frame(self.log_tab, padding="10")
        main_frame.pack(fill="both", expand=True)
        
        # 创建日志文本框
        # Create log text box
        ttk.Label(main_frame, text="Run Log:", font=self.font).pack(anchor="w", pady=5)
        self.log_text = tk.Text(main_frame, wrap="word", height=30, width=100)
        self.log_text.pack(fill="both", expand=True, pady=5)
        self.log_text.config(state="disabled")
        
        # 添加滚动条
        # Add scrollbar
        scrollbar = ttk.Scrollbar(self.log_text, command=self.log_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.log_text.config(yscrollcommand=scrollbar.set)
    
    def browse_pheno_file(self):
        """浏览Trait data文件"""
        """Browse phenotype data file"""
        filename = filedialog.askopenfilename(
            filetypes=[("Excel files", "*.xlsx;*.xls"), ("All files", "*.*")]
        )
        if filename:
            self.pheno_file_var.set(filename)
    
    def browse_geno_file(self):
        """浏览基因型 data文件"""
        """Browse genotype data file"""
        filename = filedialog.askopenfilename(
            filetypes=[("Text files", "*.txt;*.tsv"), ("All files", "*.*")]
        )
        if filename:
            self.geno_file_var.set(filename)
    
    def browse_env_file(self):
        """浏览环境因子 data文件（新增)"""
        """Browse environmental factor data file (new)"""
        filename = filedialog.askopenfilename(
            filetypes=[("Excel files", "*.xlsx;*.xls"), ("All files", "*.*")]
        )
        if filename:
            self.env_file_var.set(filename)
    
    def browse_output_dir(self):
        """浏览输出目录"""
        """Browse output directory"""
        dirname = filedialog.askdirectory()
        if dirname:
            self.output_dir_var.set(dirname)
    
    def browse_model_dir(self):
        """浏览Model目录"""
        """Browse model directory"""
        dirname = filedialog.askdirectory()
        if dirname:
            self.model_dir_var.set(dirname)
    
    def browse_new_geno_file(self):
        """浏览新样本基因型 data文件"""
        """Browse new sample genotype data file"""
        filename = filedialog.askopenfilename(
            filetypes=[("Text files", "*.txt;*.tsv"), ("All files", "*.*")]
        )
        if filename:
            self.new_geno_file_var.set(filename)
    
    def browse_new_env_file(self):
        """浏览新样本环境因子 data文件（新增)"""
        """Browse new sample environmental factor data file (new)"""
        filename = filedialog.askopenfilename(
            filetypes=[("Excel files", "*.xlsx;*.xls"), ("All files", "*.*")]
        )
        if filename:
            self.new_env_file_var.set(filename)
    
    def browse_predict_output_dir(self):
        """浏览预测结果输出目录"""
        """Browse prediction result output directory"""
        dirname = filedialog.askdirectory()
        if dirname:
            self.predict_output_dir_var.set(dirname)
    
    def update_log(self, message):
        """更新日志显示"""
        """Update log display"""
        self.log_buffer.append(message)
        self.log_text.config(state="normal")
        self.log_text.insert("end", message + "\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")
        self.update_idletasks()
    
    def start_training(self):
        """训练模型（在新线程中运行)"""
        """Start training models (runs in a new thread)"""
        # 检查必要的文件是否已选择
        # Check if necessary files are selected
        pheno_file = self.pheno_file_var.get()
        geno_file = self.geno_file_var.get()
        
        if not pheno_file or not geno_file:
            messagebox.showerror("Error", "Please select phenotype data file and genotype data file")
            return
        
        # 获取选中的性状
        # Get selected traits
        selected_traits = [trait for trait, var in self.trait_vars.items() if var.get()]
        if not selected_traits:
            messagebox.showerror("Error", "Please select at least one trait")
            return
        
        # 获取选中的Model
        # Get selected models
        selected_models = [model for model, var in self.model_vars.items() if var.get()]
        if not selected_models:
            messagebox.showerror("Error", "Please select at least one model")
            return
        
        # 禁用训练按钮，防止Repeat 点击
        # Disable training button to prevent duplicate clicks
        for widget in self.train_tab.winfo_children():
            for child in widget.winfo_children():
                if isinstance(child, ttk.Button) and child["text"] == "训练":
                    child.config(state="disabled")
        
        # 在新线程中运行训练过程，避免UI冻结
        # Run training process in new thread to avoid UI freezing
        def training_thread():
            try:
                # 清空日志
                # Clear log
                self.log_text.config(state="normal")
                self.log_text.delete(1.0, "end")
                self.log_text.config(state="disabled")
                
                # 创建系统实例，Using用户指定的输出路径
                # Create system instance using user-specified output path
                self.system = PhenotypePredictionSystem(
                    output_root=self.output_dir_var.get(),  # Using用户指定的输出目录
                    pheno_id_col=self.pheno_id_var.get(),
                    geno_id_col=self.geno_id_var.get(),
                    traits=selected_traits,
                    models=selected_models,
                    max_iterations=self.max_iter_var.get(),
                    outlier_ratio=self.outlier_ratio_var.get(),
                    max_total_outlier_ratio=self.max_total_outlier_ratio_var.get(),
                    cv_folds_small=self.cv_folds_small_var.get(),
                    cv_folds_large=self.cv_folds_large_var.get(),
                    final_cv_folds=self.final_cv_folds_var.get(),
                    repeat_cv_times=self.repeat_cv_times_var.get()
                )
                
                # 重定向print输出到日志
                # Redirect print output to log
                import sys
                class LogRedirector:
                    def __init__(self, app):
                        self.app = app
                        self.old_stdout = sys.stdout
                    
                    def write(self, message):
                        if message.strip():  # 忽略空消息
                            self.app.update_log(message.strip())
                    
                    def flush(self):
                        pass
                
                sys.stdout = LogRedirector(self)
                
                # 加载并预处理 data
                # Load and preprocess data
                self.update_log("加载和预处理 data...")
                self.system.load_and_preprocess_data(pheno_file, geno_file)
                
                #  data探索
                # Data exploration
                self.update_log("\n data探索...")
                self.system.explore_data()
                
                # 训练所有Model
                # Train all models
                self.update_log("\n训练所有Model...")
                self.system.train_all_models()
                
                self.update_log("\nAll model training complete！")
                self.update_log(f"Results saved to: {self.system.output_root}")
                
                # 恢复标准输出
                # Restore standard output
                sys.stdout = sys.__stdout__
                
                # 显示完成消息
                # Show completion message
                messagebox.showinfo("Complete", "All model training complete！")
                
            except Exception as e:
                # 恢复标准输出
                # Restore standard output
                sys.stdout = sys.__stdout__
                
                error_msg = f"训练过程中发生Error: {str(e)}"
                self.update_log(error_msg)
                messagebox.showerror("Error", error_msg)
            
            finally:
                # 重新启用训练按钮
                # Re-enable training button
                for widget in self.train_tab.winfo_children():
                    for child in widget.winfo_children():
                        if isinstance(child, ttk.Button) and child["text"] == "训练":
                            child.config(state="normal")
        
        # 启动训练线程
        # Start training thread
        thread = threading.Thread(target=training_thread)
        thread.daemon = True
        thread.start()
    
    def start_prediction(self):
        """Predict表型（在新线程中运行)"""
        """Start phenotype prediction (runs in a new thread)"""
        # 检查必要的文件是否已选择
        # Check if necessary files are selected
        model_dir = self.model_dir_var.get()
        new_geno_file = self.new_geno_file_var.get()
        
        if not model_dir or not new_geno_file:
            messagebox.showerror("Error", "Please select model directory and new sample genotype data file")
            return
        
        # 获取选中的性状
        # Get selected traits
        selected_traits = [trait for trait, var in self.predict_trait_vars.items() if var.get()]
        if not selected_traits:
            messagebox.showerror("Error", "Please select at least one trait")
            return
        
        # 获取选中的Model
        # Get selected models
        selected_models = [model for model, var in self.predict_model_vars.items() if var.get()]
        if not selected_models:
            messagebox.showerror("Error", "Please select at least one model")
            return
        
        # 禁用Predict按钮，防止Repeat 点击
        # Disable prediction button to prevent duplicate clicks
        for widget in self.predict_tab.winfo_children():
            for child in widget.winfo_children():
                if isinstance(child, ttk.Button) and child["text"] == "Predict":
                    child.config(state="disabled")
        
        # 在新线程中运行Predict过程，避免UI冻结
        # Run prediction process in new thread to avoid UI freezing
        def prediction_thread():
            try:
                # 清空日志
                # Clear log
                self.log_text.config(state="normal")
                self.log_text.delete(1.0, "end")
                self.log_text.config(state="disabled")
                
                # 创建系统实例
                # Create system instance
                self.system = PhenotypePredictionSystem(
                    output_root=self.predict_output_dir_var.get(),
                    geno_id_col=self.predict_geno_id_var.get(),
                    traits=selected_traits,
                    models=selected_models
                )
                
                # 重定向print输出到日志
                # Redirect print output to log
                import sys
                class LogRedirector:
                    def __init__(self, app):
                        self.app = app
                        self.old_stdout = sys.stdout
                    
                    def write(self, message):
                        if message.strip():  # 忽略空消息
                            self.app.update_log(message.strip())
                    
                    def flush(self):
                        pass
                
                sys.stdout = LogRedirector(self)
                
                # 加载模型 / Load model
                # Load models
                self.update_log("加载模型 / Load model...")
                self.system.load_models(model_dir)
                
                # Predict新Sample Trait
                # Predict new sample phenotypes
                self.update_log("\nPredict新Sample Trait...")
                # 获取环境因子文件（如果提供)
                # Get environmental factor file (if provided)
                new_env_file = self.new_env_file_var.get() if self.new_env_file_var.get() else None
                
                # 检查是否UsingEnsemble Prediction
                # Check if using ensemble prediction
                use_ensemble = self.use_ensemble_var.get()
                ensemble_method = self.ensemble_method_var.get() if use_ensemble else None
                
                if use_ensemble:
                    self.update_log(f"启用多ModelEnsemble Prediction，方法: {ensemble_method}")
                
                self.system.predict_phenotypes(new_geno_file, env_file=new_env_file, use_ensemble=use_ensemble, ensemble_method=ensemble_method)
                
                self.update_log("\nPhenotype prediction complete!")
                self.update_log(f"Results saved to: {self.system.output_root}")
                
                # 恢复标准输出
                # Restore standard output
                sys.stdout = sys.__stdout__
                
                # 显示完成消息
                # Show completion message
                messagebox.showinfo("Complete", "Phenotype prediction complete!")
                
            except Exception as e:
                # 恢复标准输出
                # Restore standard output
                sys.stdout = sys.__stdout__
                
                error_msg = f"Predict过程中发生Error: {str(e)}"
                self.update_log(error_msg)
                messagebox.showerror("Error", error_msg)
            
            finally:
                # 重新启用Predict按钮
                # Re-enable prediction button
                for widget in self.predict_tab.winfo_children():
                    for child in widget.winfo_children():
                        if isinstance(child, ttk.Button) and child["text"] == "Predict":
                            child.config(state="normal")
        
        # 启动Predict线程
        # Start prediction thread
        thread = threading.Thread(target=prediction_thread)
        thread.daemon = True
        thread.start()


def main():
    # 创建命令行参数解析器
    # Create command-line argument parser
    parser = argparse.ArgumentParser(description='表型Predict系统 - 支持命令行和GUI两种模式')
    subparsers = parser.add_subparsers(dest='command', help='Run command')
    
    # 训练命令参数配置 - 增加--output和--env_file参数
    # Train command parameter configuration - added --output and --env_file parameters
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--pheno', required=True, help='Trait data文件路径（Excel格式)')
    train_parser.add_argument('--geno', required=True, help='基因型 data文件路径（TSV格式)')
    train_parser.add_argument('--pheno-id', default='sample_id', help='Trait data中的Sample ID列名')
    train_parser.add_argument('--geno-id', default='sample_id', help='基因型 data中的Sample ID列名')
    train_parser.add_argument('--env_file', type=str, help='环境因子文件路径（xlsx格式)')  # 移到这里
    train_parser.add_argument('--models', nargs='+', required=True, help='要训练的Model列表，如 rr_blup rf xgboost')
    train_parser.add_argument('--outlier-ratio', type=float, default=OUTLIER_RATIO, help='每迭代Removed outlier ratio')
    train_parser.add_argument('--max-iter', type=int, default=MAX_ITERATIONS, help='最大清洗迭代数')
    train_parser.add_argument('--max-total-outlier', type=float, default=MAX_TOTAL_OUTLIER, help='Upper limit of total outlier removal ratio')
    train_parser.add_argument('--cv-folds-small', type=int, default=CV_FOLDS_SMALL, help='小样本集交叉验证-fold数')
    train_parser.add_argument('--cv-folds-large', type=int, default=CV_FOLDS_LARGE, help='大样本集交叉验证-fold数')
    train_parser.add_argument('--final-cv-folds', type=int, default=FINAL_CV_FOLDS, help='最佳模型最终交叉验证-fold数')
    train_parser.add_argument('--repeat-cv', type=int, default=REPEAT_CV_TIMES, help='交叉验证重复次数')
    train_parser.add_argument('--traits', nargs='+', required=True, help='List of traits to analyze')
    train_parser.add_argument('--output', default='phenotype_genotype_analysis_results', help='结果输出目录（可指定保存路径)')
    
    # model参数自定义参数
    # Model parameter customization
    train_parser.add_argument('--rf-params', type=str, help='RFModel参数字典，JSON格式，例如：{\"n_estimators\": 200, \"max_depth\": 10}')
    train_parser.add_argument('--xgb-params', type=str, help='XGBoostModel参数字典，JSON格式，例如：{\"learning_rate\": 0.05, \"max_depth\": 6}')
    train_parser.add_argument('--lgb-params', type=str, help='LightGBMModel参数字典，JSON格式，例如：{\"num_leaves\": 127, \"learning_rate\": 0.05}')
    
    # Predict命令参数配置
    # Predict command parameter configuration
    predict_parser = subparsers.add_parser('predict', help='Predict phenotypes')
    predict_parser.add_argument('--model-dir', required=True, help='Model目录路径')
    predict_parser.add_argument('--geno', required=True, help='新样本基因型 data文件路径（TSV格式)')
    predict_parser.add_argument('--geno-id', default='sample_id', help='基因型 data中的Sample ID列名')
    predict_parser.add_argument('--env_file', type=str, help='环境因子文件路径（xlsx格式)')  # Predict时也可能需要
    predict_parser.add_argument('--models', nargs='+', required=True, help='要Using的Model列表')
    predict_parser.add_argument('--traits', nargs='+', required=True, help='List of traits to predict')
    predict_parser.add_argument('--output', default='phenotype_genotype_analysis_results', help='预测结果输出目录')
    predict_parser.add_argument('--ensemble-methods', nargs='+', default=['mean', 'median'],
                               choices=['mean', 'median', 'weighted'],
                               help='Model集成方法，默认Using均Value和中位数集成')
    predict_parser.add_argument('--actual-file', type=str, help='Actual Value文件路径（Excel格式)，用于correlation analysis')
    predict_parser.add_argument('--compare-with-actual', action='store_true', help='是否 vs Actual Value进行对比分析')
    
    # GUI模式参数
    # GUI mode parameters
    subparsers.add_parser('gui', help='Launch graphical user interface')
    
    # 解析命令行参数
    # Parse command-line arguments
    args = parser.parse_args()
    
    # 根据命令执行相应操作
    # Execute corresponding operation based on command
    if args.command == 'train':
        # 解析Model自定义参数
        # Parse model custom parameters
        model_params = {}
        if args.rf_params:
            import json
            model_params['rf'] = json.loads(args.rf_params)
        if args.xgb_params:
            import json
            model_params['xgb'] = json.loads(args.xgb_params)
        if args.lgb_params:
            import json
            model_params['lgb'] = json.loads(args.lgb_params)
            
        # 命令行模式训练
        # Command-line mode training
        system = PhenotypePredictionSystem(
            output_root=args.output,
            pheno_id_col=args.pheno_id,
            geno_id_col=args.geno_id,
            env_file=args.env_file,  # 传递环境因子文件
            traits=args.traits,
            models=args.models,
            max_iterations=args.max_iter,
            outlier_ratio=args.outlier_ratio,
            max_total_outlier_ratio=args.max_total_outlier,
            cv_folds_small=args.cv_folds_small,
            cv_folds_large=args.cv_folds_large,
            final_cv_folds=args.final_cv_folds,
            repeat_cv_times=args.repeat_cv,
            model_params=model_params
        )
        # 加载 data并训练模型
        # Load data and train models
        system.load_and_preprocess_data(args.pheno, args.geno)
        system.explore_data()
        system.train_all_models()
        print("\nAll model training complete！")
        print(f"Results saved to: {system.output_root}")  # 显示实际保存路径 
       
    elif args.command == 'predict':
 
       # 命令行模式Predict
       # Command-line mode prediction
        system = PhenotypePredictionSystem(
            output_root=args.output,
            geno_id_col=args.geno_id,
            traits=args.traits,
            models=args.models
        )
        # 加载模型 / Load model
        # Load models
        print("加载模型 / Load model...")
        system.load_models(args.model_dir)

        # Predict新Sample Trait
        # Predict new sample phenotypes
        print("\nPredict新Sample Trait...")
        system.predict_phenotypes(args.geno, args.env_file, ensemble_methods=args.ensemble_methods, 
                                compare_with_actual=args.compare_with_actual, actual_file=args.actual_file)  # 传递环境因子文件、集成方法和Actual Value文件
        print("\nPhenotype prediction complete!")
        print(f"Results saved to: {system.output_root}")     

    elif args.command == 'gui':

        # 启动GUI模式 - 保留图形界面中的输出路径选择功能
        # Start GUI mode - retain output path selection functionality in GUI
        app = Application()
        # 设置ttk样式
        # Set ttk style
        style = ttk.Style()
        style.configure("Accent.TButton", font=('SimHei', 10, 'bold'))
        app.mainloop()
        
    else:
        # 没有指定命令，显示帮助Info
        # No command specified, display help information
        parser.print_help()



if __name__ == "__main__":
    main()
    


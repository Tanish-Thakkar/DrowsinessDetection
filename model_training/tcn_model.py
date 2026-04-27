"""
tcn_model.py — AI Model Layer: TCN + Multi-head Attention
Temporal Convolutional Network with causal dilated convolutions
and a multi-head attention mechanism for multi-task fatigue inference.

Architecture:
    Input (batch, seq_len, feature_dim)
        → TCN blocks (dilated causal conv, residual)
        → Multi-head Self-Attention
        → Global average pooling
        → Dense layers
        → Multi-task outputs: [drowsiness_score, eye_closure_prob, yawn_prob]
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np


# ─── TCN Residual Block ────────────────────────────────────────────────────────

def _tcn_block(
    x: tf.Tensor,
    filters: int,
    kernel_size: int,
    dilation_rate: int,
    dropout_rate: float = 0.2,
) -> tf.Tensor:
    """
    One TCN residual block with causal dilated convolution + layer norm.
    Uses same padding with manual causal padding for dilation > 1.
    """
    padding = (kernel_size - 1) * dilation_rate

    # Path 1: Conv branch
    h = layers.ZeroPadding1D((padding, 0))(x)
    h = layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        padding="valid",
        activation=None,
        kernel_initializer="he_normal",
    )(h)
    h = layers.LayerNormalization()(h)
    h = layers.Activation("gelu")(h)
    h = layers.SpatialDropout1D(dropout_rate)(h)

    # Second conv (same dilation)
    h = layers.ZeroPadding1D((padding, 0))(h)
    h = layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        padding="valid",
        activation=None,
        kernel_initializer="he_normal",
    )(h)
    h = layers.LayerNormalization()(h)
    h = layers.Activation("gelu")(h)
    h = layers.SpatialDropout1D(dropout_rate)(h)

    # Residual connection (1×1 conv to match channels if needed)
    if x.shape[-1] != filters:
        x = layers.Conv1D(filters, 1, padding="same")(x)

    return layers.Add()([x, h])


# ─── Multi-head Attention ──────────────────────────────────────────────────────

def _attention_block(x: tf.Tensor, num_heads: int = 4, key_dim: int = 32) -> tf.Tensor:
    """
    Transformer-style multi-head self-attention with residual + norm.
    """
    attn_out = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=0.1,
    )(x, x)
    x = layers.LayerNormalization()(layers.Add()([x, attn_out]))

    # Feed-forward sublayer
    ff = layers.Dense(x.shape[-1] * 2, activation="gelu")(x)
    ff = layers.Dense(x.shape[-1])(ff)
    x = layers.LayerNormalization()(layers.Add()([x, ff]))
    return x


# ─── Build Model ──────────────────────────────────────────────────────────────

def build_tcn_attention_model(
    sequence_length: int = 30,
    feature_dim: int = 8,
    tcn_filters: int = 64,
    tcn_kernel_size: int = 3,
    tcn_dilations: list = None,
    attention_heads: int = 4,
    attention_key_dim: int = 32,
    dense_units: list = None,
    dropout_rate: float = 0.3,
) -> Model:
    """
    Build TCN + Multi-head Attention model for multi-task drowsiness detection.

    Returns:
        Keras Model with 3 outputs: [drowsiness_score, eye_closure_prob, yawn_prob]
    """
    if tcn_dilations is None:
        tcn_dilations = [1, 2, 4, 8]
    if dense_units is None:
        dense_units = [128, 64]

    inputs = layers.Input(shape=(sequence_length, feature_dim), name="sequence_input")

    # TCN stack
    x = inputs
    for dil in tcn_dilations:
        x = _tcn_block(x, tcn_filters, tcn_kernel_size, dil, dropout_rate)

    # Multi-head self-attention
    x = _attention_block(x, num_heads=attention_heads, key_dim=attention_key_dim)

    # Global average pooling → collapse temporal dimension
    x = layers.GlobalAveragePooling1D()(x)

    # Dense head
    for units in dense_units:
        x = layers.Dense(units, activation="gelu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout_rate)(x)

    # Multi-task output heads (sigmoid → [0, 1])
    drowsiness  = layers.Dense(1, activation="sigmoid", name="drowsiness_score")(x)
    eye_closure = layers.Dense(1, activation="sigmoid", name="eye_closure_prob")(x)
    yawn        = layers.Dense(1, activation="sigmoid", name="yawn_prob")(x)

    # Concatenate for single-tensor output (required for TFLite)
    output = layers.Concatenate(name="output")([drowsiness, eye_closure, yawn])

    model = Model(inputs=inputs, outputs=output, name="DrowseGuard_TCN_Attention")
    return model


if __name__ == "__main__":
    model = build_tcn_attention_model()
    model.summary()
    # Test forward pass
    dummy = np.random.randn(4, 30, 8).astype(np.float32)
    out = model(dummy)
    print(f"Output shape: {out.shape}")   # (4, 3)

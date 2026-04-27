"""
bilstm_model.py — AI Model Layer: BiLSTM + Attention (Fallback)
Bidirectional LSTM with Bahdanau-style attention for multi-task fatigue inference.
Use this when TCN inference is too slow on target hardware.

Architecture:
    Input (batch, seq_len, feature_dim)
        → Input projection (Dense)
        → BiLSTM layer 1 + residual
        → BiLSTM layer 2
        → Bahdanau Attention
        → Dense head
        → Multi-task outputs: [drowsiness_score, eye_closure_prob, yawn_prob]
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np


# ─── Bahdanau (Additive) Attention ────────────────────────────────────────────

class BahdanauAttention(layers.Layer):
    """
    Soft attention over the temporal dimension.
    Produces a context vector as weighted sum of LSTM hidden states.
    """

    def __init__(self, units: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.W = layers.Dense(units, use_bias=False)
        self.V = layers.Dense(1, use_bias=False)

    def call(self, hidden_states: tf.Tensor) -> tf.Tensor:
        # hidden_states: (batch, seq, features)
        score = self.V(tf.nn.tanh(self.W(hidden_states)))  # (batch, seq, 1)
        weights = tf.nn.softmax(score, axis=1)             # (batch, seq, 1)
        context = tf.reduce_sum(weights * hidden_states, axis=1)  # (batch, features)
        return context

    def get_config(self):
        cfg = super().get_config()
        return cfg


# ─── Build Model ──────────────────────────────────────────────────────────────

def build_bilstm_attention_model(
    sequence_length: int = 30,
    feature_dim: int = 8,
    projection_units: int = 32,
    lstm_units_1: int = 128,
    lstm_units_2: int = 64,
    attention_units: int = 64,
    dense_units: list = None,
    dropout_rate: float = 0.3,
    recurrent_dropout: float = 0.1,
) -> Model:
    """
    Build BiLSTM + Bahdanau Attention model for drowsiness detection.

    Returns:
        Keras Model with single (batch, 3) output tensor.
    """
    if dense_units is None:
        dense_units = [128, 64]

    inputs = layers.Input(shape=(sequence_length, feature_dim), name="sequence_input")

    # Input projection (stabilises training with normalised features)
    x = layers.Dense(projection_units, activation="linear", name="input_proj")(inputs)
    x = layers.LayerNormalization()(x)

    # BiLSTM layer 1 (return sequences for layer 2 and attention)
    lstm1 = layers.Bidirectional(
        layers.LSTM(
            lstm_units_1,
            return_sequences=True,
            dropout=dropout_rate,
            recurrent_dropout=recurrent_dropout,
            kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        ),
        name="bilstm_1",
    )(x)
    lstm1 = layers.LayerNormalization()(lstm1)

    # Residual: project input to lstm1 width if needed
    if x.shape[-1] != lstm1.shape[-1]:
        x_res = layers.Dense(lstm1.shape[-1])(x)
    else:
        x_res = x
    lstm1 = layers.Add()([lstm1, x_res])

    # BiLSTM layer 2
    lstm2 = layers.Bidirectional(
        layers.LSTM(
            lstm_units_2,
            return_sequences=True,
            dropout=dropout_rate,
            recurrent_dropout=recurrent_dropout,
        ),
        name="bilstm_2",
    )(lstm1)
    lstm2 = layers.LayerNormalization()(lstm2)

    # Bahdanau Attention → context vector
    context = BahdanauAttention(units=attention_units, name="attention")(lstm2)
    context = layers.Dropout(dropout_rate)(context)

    # Dense head
    h = context
    for i, units in enumerate(dense_units):
        h = layers.Dense(units, activation="gelu", name=f"dense_{i}")(h)
        h = layers.BatchNormalization()(h)
        h = layers.Dropout(dropout_rate)(h)

    # Multi-task output heads
    drowsiness  = layers.Dense(1, activation="sigmoid", name="drowsiness_score")(h)
    eye_closure = layers.Dense(1, activation="sigmoid", name="eye_closure_prob")(h)
    yawn        = layers.Dense(1, activation="sigmoid", name="yawn_prob")(h)

    output = layers.Concatenate(name="output")([drowsiness, eye_closure, yawn])

    model = Model(
        inputs=inputs,
        outputs=output,
        name="DrowseGuard_BiLSTM_Attention",
    )
    return model


if __name__ == "__main__":
    model = build_bilstm_attention_model()
    model.summary()
    dummy = np.random.randn(4, 30, 8).astype(np.float32)
    out = model(dummy, training=False)
    print(f"Output shape: {out.shape}")   # (4, 3)

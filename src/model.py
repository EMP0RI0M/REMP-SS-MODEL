import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

class AttentionLayer(layers.Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight', 
                                 shape=(input_shape[-1], 1), 
                                 initializer='random_normal', 
                                 trainable=True)
        self.b = self.add_weight(name='attention_bias', 
                                 shape=(input_shape[1], 1), 
                                 initializer='zeros', 
                                 trainable=True)
        super(AttentionLayer, self).build(input_shape)

    def call(self, x):
        e = tf.nn.tanh(tf.matmul(x, self.W) + self.b)
        a = tf.nn.softmax(e, axis=1)
        output = x * a
        return tf.reduce_sum(output, axis=1), a

    def get_config(self):
        config = super().get_config()
        return config

def build_aegis_multitask_model(input_shape):
    """
    Builds the advanced Aegis Multi-Task model.
    Architecture: 1D-CNN -> BiLSTM -> Attention -> Multiple Heads
    """
    inputs = layers.Input(shape=input_shape)
    
    # Guardian Noise Injection (Improves Generalization)
    x = layers.GaussianNoise(0.01)(inputs)

    # 1D-CNN Feature Extraction
    x = layers.Conv1D(64, kernel_size=5, padding='same', kernel_regularizer=regularizers.l2(0.01))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.4)(x)
    
    x = layers.Conv1D(128, kernel_size=3, padding='same', kernel_regularizer=regularizers.l2(0.01))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.4)(x)

    # Temporal Modeling with BiLSTM
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, kernel_regularizer=regularizers.l2(0.01)))(x)
    x = layers.Dropout(0.5)(x)
    
    # Attention Layer
    context_vector, attention_weights = AttentionLayer(name='attention_weights')(x)
    context_vector = layers.Dropout(0.5)(context_vector)

    # Multi-Task Heads
    # 1. Stress Prediction (Main Task)
    stress_head = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01))(context_vector)
    stress_head = layers.Dropout(0.5)(stress_head)
    stress_out = layers.Dense(3, activation='softmax', name='stress')(stress_head)

    # 2. Emotional State (Secondary Task)
    emotion_head = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01))(context_vector)
    emotion_head = layers.Dropout(0.5)(emotion_head)
    emotion_out = layers.Dense(4, activation='softmax', name='emotion')(emotion_head) 

    # 3. Anomaly Score (Regression)
    anomaly_head = layers.Dense(16, activation='relu')(context_vector)
    anomaly_out = layers.Dense(1, activation='sigmoid', name='anomaly')(anomaly_head)

    # 4. Fatigue Level (Regression)
    fatigue_head = layers.Dense(16, activation='relu')(context_vector)
    fatigue_out = layers.Dense(1, activation='sigmoid', name='fatigue')(fatigue_head)

    model = models.Model(inputs=inputs, outputs=[stress_out, emotion_out, anomaly_out, fatigue_out])
    
    return model

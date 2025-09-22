import numpy as np, pickle, tensorflow as tf

# load dữ liệu
data = np.load("data.npz")
X_train, X_test = data['X_train'], data['X_test']
y_train, y_test = data['y_train'], data['y_test']

# load tên nhãn
with open("labels.pkl", "rb") as f:
    label_names = pickle.load(f)

# xây ANN đơn giản chống overfit
model = tf.keras.models.Sequential([
    tf.keras.layers.Flatten(input_shape=(60, 60, 3)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(len(label_names), activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# train
model.fit(
    X_train, y_train,
    epochs=7,
    batch_size=16,
    validation_data=(X_test, y_test)
)

model.save("model.h5")
print("✅ Đã train xong và lưu model.h5")

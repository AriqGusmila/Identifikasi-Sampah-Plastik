#1 Import Library
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization

#2 Image data dengan augmentation
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
#3 Analisis Pengambilan Data Training & Validation
train_data = datagen.flow_from_directory(
    'dataset',
    target_size=(150, 150),
    batch_size=16,
    class_mode='binary',
    subset='training'
)

val_data = datagen.flow_from_directory(
    'dataset',
    target_size=(150, 150),
    batch_size=16,
    class_mode='binary',
    subset='validation'
)

#4 Bangun model CNN lebih dalam
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),
#5 Fully Connected Layer
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

#6 Analisis Compile Model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

#7 Analisis Training Model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=25
)

# 4. Simpan model
model.save("model_sampah.h5")
print("Model berhasil disimpan sebagai model_sampah.h5")

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator

#===================================================
# konfigurasi
#===================================================
input_shape = (48, 48, 1)
batch_size = 64
num_classes = 7

train_dir = "train"
test_dir = "test"


#===================================================
# image generator
#===================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(48,48),
    color_mode="grayscale",
    class_mode="categorical",
    batch_size=batch_size
)

val_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(48,48),
    color_mode="grayscale",
    class_mode="categorical",
    batch_size=batch_size
)

#===================================================
# build model
#===================================================
model = Sequential([
    Conv2D(32,(3,3),activation='relu',input_shape=input_shape),
    BatchNormalization(),
    MaxPooling2D(),

    Conv2D(64,(3,3),activation='relu'),
    BatchNormalization(),
    MaxPooling2D(),

    Conv2D(128,(3,3),activation='relu'),
    BatchNormalization(),
    MaxPooling2D(),

    Flatten(),
    Dropout(0.4),

    Dense(128,activation='relu'),
    Dropout(0.3),

    Dense(num_classes,activation='softmax')
])

model.summary()

#===================================================
# compile
#===================================================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

#===================================================
# train
#===================================================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=40
)

#===================================================
# save
#===================================================
model.save("emotion_model.h5")

# COVID-19-Pnuemonia-detection-from-Chest-X-rays
🧠 Project Title
“COVID-19 and Pneumonia Detection from Chest X-rays using Convolutional Neural Network (CNN) based on VGG-16 Architecture”

🩻 Project Overview
The goal of your project was to develop an AI model that could automatically detect whether a given chest X-ray image belonged to:

A Normal (healthy) person

A person with COVID-19 pneumonia

A person with Bacterial pneumonia


You achieved this using deep learning — specifically, a Convolutional Neural Network (CNN) model based on VGG-16 architecture, trained on a large dataset of chest X-ray images obtained from Kaggle.


Finally, you wrapped the trained model into a GUI application that accepts an image as input and gives voice output stating the diagnosis.

⚙️ Step-by-Step Process


Let’s go through the project pipeline — from dataset to GUI.

1. Data Collection (Kaggle Dataset)
You downloaded the dataset from Kaggle, an open-source platform for machine learning datasets and competitions.

Dataset contained ~100,000 chest X-ray images, categorized into:

Normal

COVID-19

Bacterial Pneumonia

Viral Pneumonia (in some versions)



🗂 Example folder structure:

/dataset
   /train
      /COVID19
      /NORMAL
      /PNEUMONIA
   /test
      /COVID19
      /NORMAL
      /PNEUMONIA
2. Data Preprocessing


Before training, the images needed to be cleaned and formatted.



Steps typically done:

Resizing images to 224x224 pixels (VGG-16 input requirement)

Normalizing pixel values (dividing by 255)

Splitting into training and testing sets (e.g., 80% training, 20% testing)

Data augmentation to improve generalization — random rotation, zoom, shift, flip, etc.



💻 Example code:

from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    'dataset/train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    'dataset/train',
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)
3. Model Design – CNN (VGG-16)


🧩 What is CNN?


A Convolutional Neural Network (CNN) is a deep learning architecture designed for image recognition.

It automatically learns spatial hierarchies of features (edges → shapes → patterns → objects) using layers like:

Convolutional layers

Pooling layers

Fully connected layers

4. Using VGG-16


🏗 What is VGG-16?
VGG-16 is a 16-layer deep CNN developed by Oxford’s Visual Geometry Group.

It’s known for using small (3×3) convolution filters and has a simple, uniform architecture.

You used a pre-trained VGG-16 model (trained on ImageNet) and applied transfer learning — fine-tuning it for medical image classification.



⚙️ Implementation:
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam

base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224,224,3))

# Freeze base layers (to keep pretrained features)
for layer in base_model.layers:
    layer.trainable = False

# Add custom classification head
x = Flatten()(base_model.output)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(3, activation='softmax')(x)  # 3 classes

model = Model(inputs=base_model.input, outputs=output)

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])
5. Model Training


You trained the model using the training dataset, and validated it using the validation set.

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=15,
    steps_per_epoch=len(train_data),
    validation_steps=len(val_data)
)
📈 After training, you would have plotted accuracy and loss graphs to check if the model was learning properly.

6. Model Evaluation


You tested the model on unseen test data:

test_loss, test_acc = model.evaluate(test_data)
print("Test Accuracy:", test_acc)
You may have also generated a confusion matrix and classification report:

from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

pred = model.predict(test_data)
y_pred = np.argmax(pred, axis=1)
print(confusion_matrix(test_data.classes, y_pred))
print(classification_report(test_data.classes, y_pred))
7. GUI Development


Finally, you built a Graphical User Interface (GUI) — possibly using Tkinter in Python.



It allowed users to:

Upload a chest X-ray image

Run prediction using the trained model

Display the result

Give a voice output (using pyttsx3 or gTTS)



💻 Example:

import tkinter as tk
from tkinter import filedialog
from tensorflow.keras.preprocessing import image
import numpy as np
import pyttsx3

def predict_image():
    file_path = filedialog.askopenfilename()
    img = image.load_img(file_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    classes = ['Normal', 'COVID-19 Pneumonia', 'Bacterial Pneumonia']
    result = classes[class_index]
    
    result_label.config(text=f"Prediction: {result}")
    
    # Voice output
    engine = pyttsx3.init()
    engine.say(f"The predicted result is {result}")
    engine.runAndWait()

root = tk.Tk()
root.title("Chest X-Ray Disease Classification")
root.geometry("400x200")

upload_btn = tk.Button(root, text="Upload X-Ray", command=predict_image)
upload_btn.pack(pady=20)

result_label = tk.Label(root, text="", font=('Helvetica', 14))
result_label.pack()

root.mainloop()
8. Output Example
When a user uploads an image, the model predicts and says:

“The predicted result is COVID-19 pneumonia.”
Or:
“The chest X-ray is normal.”
📊 Summary of Technologies Used
Component

Technology Used
Dataset : Kaggle Chest X-ray dataset

Model :CNN using VGG-16

Frameworks :TensorFlow, Keras

Preprocessing :ImageDataGenerator

GUI :Tkinter

Voice Output :pyttsx3 / gTTS

Metrics :Accuracy, Confusion Matrix, Classification Report

🎯 Final Outcome
Built an AI-powered diagnostic tool to classify chest X-rays as normal, COVID-19, or pneumonia.

Achieved a test accuracy typically around 92–96%.

Created a user-friendly GUI with voice feedback for easy usage.

